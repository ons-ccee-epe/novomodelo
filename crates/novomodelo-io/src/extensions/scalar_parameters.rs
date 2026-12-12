//! Parsing for the scalar parameters JSON case file.
//!
//! ## JSON schema (`constraints/generic_parameters.json`)
//!
//! The case file stores scalar parameters as a JSON object with a single
//! top-level key `"scalar_parameters"` whose value is an array of parameter
//! objects. Each parameter object has `"id"`, `"name"`, and `"kind"` fields,
//! plus kind-specific payload fields at the same level:
//!
//! ```json
//! {
//!   "scalar_parameters": [
//!     { "id": 1, "name": "discount_rate", "kind": "constant", "value": 0.05 },
//!     { "id": 2, "name": "demand", "kind": "per_stage",
//!       "values": [[0, 100.0], [1, 110.0], [2, 105.0]] },
//!     { "id": 3, "name": "wet_season_factor", "kind": "seasonal",
//!       "values": [[0, 1.2], [1, 0.8]] },
//!     { "id": 4, "name": "hydro_prod", "kind": "computed",
//!       "computed_spec": { "tag": "equivalent_productivity", "hydro_id": 7 } },
//!     { "id": 5, "name": "scaled_demand", "kind": "expression",
//!       "expression": "@discount_rate * @demand" }
//!   ]
//! }
//! ```
//!
//! All variant discriminators (`kind`, `tag`) use `snake_case`.
//!
//! ### `kind` variants and payload fields
//!
//! | `kind`      | Extra fields                                                          |
//! | ----------- | --------------------------------------------------------------------- |
//! | `constant`  | `"value": <f64>` — one value for all stages                          |
//! | `per_stage` | `"values": [[stage_id, value], ...]` — contiguous from 0, sorted     |
//! | `seasonal`  | `"values": [[season_id, value], ...]`                                 |
//! | `computed`  | `"computed_spec": { "tag": "<variant>", "hydro_id": <int> }`         |
//! | `per_stage_block` | `"block_values": [[stage_id, block_id, value], ...]` — unique `(stage_id, block_id)`, sorted |
//! | `expression` | `"expression": "<arithmetic over @name>"` — evaluated per stage and block from the referenced parameters |
//!
//! ### `expression` bodies
//!
//! A body reads other parameters of this file by `@name`, in any declaration order, with
//! `+ - * /`, unary minus, parentheses and numeric literals. It may not contain an LP
//! variable, a relation, or a named expression from `generic_constraints.json`, and the
//! references must not form a cycle.
//!
//! ### `per_stage` contiguity rule
//!
//! The `stage_id` integers in a `"per_stage"` `"values"` array must form a
//! contiguous range starting at `0` (i.e. `[0, 1, 2, …, N-1]`).  Duplicate
//! `stage_id` keys and gaps are both rejected at parse time.  The in-memory
//! representation strips the stage indices and stores a dense `Vec<f64>`.
//!
//! ### `seasonal` uniqueness rule
//!
//! Duplicate `season_id` keys within a single `"seasonal"` `"values"` array
//! are rejected at parse time.  This is an authoring error; the parser does
//! **not** silently deduplicate.
//!
//! ### `computed_spec` tag values
//!
//! | `tag`                     | Meaning                                  |
//! | ------------------------- | ---------------------------------------- |
//! | `equivalent_productivity` | Equivalent productivity coefficient      |
//! | `accumulated_productivity`| Accumulated productivity coefficient     |
//! | `reference_volume`        | Reference reservoir volume               |
//! | `reference_turbine`       | Reference turbine flow                   |
//! | `min_storage`             | Minimum operational storage              |
//! | `max_storage`             | Maximum operational storage              |
//! | `specific_productivity`   | Specific productivity                    |
//! | `integrated_equivalent_productivity`  | Storage-range mean equivalent productivity  |
//! | `integrated_accumulated_productivity` | Storage-range mean accumulated productivity |
//! | `max_stored_energy`                   | Maximum stored energy over the physical per-stage storage range |
//!
//! ## Rejection rules
//!
//! The parser rejects with [`crate::LoadError::SchemaError`]:
//!
//! - Duplicate `id` across entries.
//! - Duplicate `name` across entries (case-sensitive).
//! - Empty `name` or `name` with leading/trailing whitespace.
//! - `"seasonal"` entries with duplicate `season_id` keys.
//! - `"per_stage"` entries whose `stage_id` keys are not a contiguous range
//!   from 0, or that contain duplicates.
//! - `"per_stage_block"` entries with a duplicate `(stage_id, block_id)` pair.
//! - A payload field that the entry's `kind` does not own (see the `kind`
//!   table) is rejected, as is the entry's own payload field when it is absent.
//! - Non-finite `value` fields (NaN, ±∞).
//! - An `"expression"` body that fails to parse or lower, at
//!   `scalar_parameters[i].expression`, quoting the offending fragment.
//! - An `"expression"` kind without an `expression` body.
//! - An `"expression"` reference cycle, at `scalar_parameters`.
//!
//! Top-level parse failures (malformed JSON) and unknown JSON fields return
//! [`crate::LoadError::ParseError`].  I/O failures return [`crate::LoadError`].
//!
//! ## Output ordering
//!
//! The returned `Vec<ScalarParameter>` is sorted ascending by `id.0`,
//! regardless of the order entries appear in the file.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::Path;

use novomodelo_core::{ComputedParameter, EntityId, ParameterKind, ScalarParameter};
use serde::Deserialize;

use crate::LoadError;
use crate::constraints::reference_cycles::detect_cycles;
use crate::expression::lower::lower_scalar_body;
use crate::schema_reason::SchemaReason;
use crate::schema_reason::common::{CommonReason, CycleKind};
use crate::schema_reason::scalar_parameters::ScalarParametersReason;

// Intermediate types with inline payload fields: `ScalarParameter` cannot be
// deserialized directly because the JSON places payload fields flat alongside
// `id`/`name`, and `#[serde(flatten)]` does not cooperate with `tag = "kind"`.

// No deny_unknown_fields here: editor keys such as `$schema` must load.
/// Root object of `generic_parameters.json`.
///
/// Top-level keys other than `scalar_parameters`, such as `$schema`, are
/// ignored; an unknown key inside an entry is an error.
#[derive(Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub(crate) struct ScalarParametersFile {
    /// `$schema` field — informational, not validated.
    #[serde(rename = "$schema", default)]
    _schema: Option<String>,
    /// Array of scalar parameter entries.
    scalar_parameters: Vec<ScalarParameterJsonEntry>,
}

/// One parameter entry.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub(crate) struct ScalarParameterJsonEntry {
    /// Stable numeric identifier; unique within the file.
    id: i32,
    /// Human-readable name; unique within the file. Used as the `@name` reference
    /// from `generic_constraints.json`.
    name: String,
    /// Selects the one payload field the entry carries; every other payload
    /// field must be absent.
    kind: RawParameterKind,
    /// Scalar value. Required when `kind == "constant"`; must be absent for all
    /// other kinds.
    value: Option<f64>,
    /// `[[key, value], ...]` pairs. Required when `kind == "per_stage"` (keys are
    /// stage ids, must be a contiguous range starting at 0) or
    /// `kind == "seasonal"` (keys are season ids, must be unique); must be absent
    /// for all other kinds.
    values: Option<Vec<(i32, f64)>>,
    /// Computed-parameter specification. Required when `kind == "computed"`;
    /// must be absent for all other kinds.
    computed_spec: Option<ComputedParameter>,
    /// `[[stage_id, block_id, value], ...]` triples. Required when
    /// `kind == "per_stage_block"` (each `(stage_id, block_id)` pair unique);
    /// must be absent for all other kinds.
    block_values: Option<Vec<(i32, i32, f64)>>,
    /// Arithmetic over `@name` references to other parameters of this file.
    /// Required when `kind == "expression"`; must be absent for all other kinds.
    expression: Option<String>,
}

/// `kind` discriminator of a `generic_parameters.json` entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub(crate) enum RawParameterKind {
    /// One value for every stage, in `value`.
    Constant,
    /// One value per stage, in `values` keyed by stage id.
    PerStage,
    /// One value per season, in `values` keyed by season id.
    Seasonal,
    /// A quantity derived from hydro data, in `computed_spec`.
    Computed,
    /// One value per stage and block, in `block_values`.
    PerStageBlock,
    /// A program over other scalar parameters, in `expression`.
    Expression,
}

impl RawParameterKind {
    const ALL: [RawParameterKind; 6] = [
        Self::Constant,
        Self::PerStage,
        Self::Seasonal,
        Self::Computed,
        Self::PerStageBlock,
        Self::Expression,
    ];

    /// The one payload field this kind owns; no `_` arm, so a new kind must name its field.
    fn payload_field(self) -> PayloadField {
        match self {
            Self::Constant => PayloadField::Value,
            Self::PerStage | Self::Seasonal => PayloadField::Values,
            Self::Computed => PayloadField::ComputedSpec,
            Self::PerStageBlock => PayloadField::BlockValues,
            Self::Expression => PayloadField::Expression,
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Constant => "constant",
            Self::PerStage => "per_stage",
            Self::Seasonal => "seasonal",
            Self::Computed => "computed",
            Self::PerStageBlock => "per_stage_block",
            Self::Expression => "expression",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PayloadField {
    Value,
    Values,
    ComputedSpec,
    BlockValues,
    Expression,
}

impl PayloadField {
    const ALL: [PayloadField; 5] = [
        Self::Value,
        Self::Values,
        Self::ComputedSpec,
        Self::BlockValues,
        Self::Expression,
    ];

    fn as_str(self) -> &'static str {
        match self {
            Self::Value => "value",
            Self::Values => "values",
            Self::ComputedSpec => "computed_spec",
            Self::BlockValues => "block_values",
            Self::Expression => "expression",
        }
    }

    fn is_present(self, entry: &ScalarParameterJsonEntry) -> bool {
        let ScalarParameterJsonEntry {
            value,
            values,
            computed_spec,
            block_values,
            expression,
            ..
        } = entry;
        match self {
            Self::Value => value.is_some(),
            Self::Values => values.is_some(),
            Self::ComputedSpec => computed_spec.is_some(),
            Self::BlockValues => block_values.is_some(),
            Self::Expression => expression.is_some(),
        }
    }
}

/// An entry's kind after the per-entry checks; an `"expression"` body waits for
/// every name of the file before it is lowered.
enum Converted<'a> {
    Done(ParameterKind),
    Deferred(&'a str),
}

// ── Public API ────────────────────────────────────────────────────────────────

/// Parse `constraints/generic_parameters.json` and return a fully-assembled,
/// sorted parameter vector.
///
/// # Errors
///
/// | Condition                                     | Error variant                  |
/// | --------------------------------------------- | ------------------------------ |
/// | File not found or permission denied           | [`LoadError`]              |
/// | Malformed JSON                                | [`LoadError::ParseError`]      |
/// | Unknown JSON field in any entry               | [`LoadError::ParseError`]      |
/// | Unknown `kind` value in any entry             | [`LoadError::ParseError`]      |
/// | Duplicate `id` across entries                 | [`LoadError::SchemaError`]     |
/// | Duplicate `name` across entries               | [`LoadError::SchemaError`]     |
/// | Empty or whitespace-trimmed `name`            | [`LoadError::SchemaError`]     |
/// | Duplicate `season_id` in `"seasonal"` values  | [`LoadError::SchemaError`]     |
/// | Non-contiguous `stage_id` in `"per_stage"`    | [`LoadError::SchemaError`]     |
/// | Duplicate `stage_id` in `"per_stage"` values  | [`LoadError::SchemaError`]     |
/// | Duplicate `(stage_id, block_id)` in `"per_stage_block"` | [`LoadError::SchemaError`] |
/// | Payload field not owned by the entry's `kind` / own field absent | [`LoadError::SchemaError`] |
/// | Non-finite numeric value                      | [`LoadError::SchemaError`]     |
/// | `"expression"` body that fails to parse or lower | [`LoadError::SchemaError`]  |
/// | `"expression"` kind without an `expression` body | [`LoadError::SchemaError`]  |
/// | `"expression"` reference cycle                | [`LoadError::SchemaError`]     |
///
/// # Examples
///
/// ```no_run
/// use novomodelo_io::parse_scalar_parameters_json;
/// use std::path::Path;
///
/// let params = parse_scalar_parameters_json(
///     Path::new("constraints/generic_parameters.json")
/// ).expect("valid parameters file");
/// println!("loaded {} parameters", params.len());
/// ```
pub fn parse_scalar_parameters_json(path: &Path) -> Result<Vec<ScalarParameter>, LoadError> {
    let text = std::fs::read_to_string(path).map_err(|e| LoadError::io(path, e))?;

    let file: ScalarParametersFile =
        serde_json::from_str(&text).map_err(|e| LoadError::json(path, &e))?;

    let entries = file.scalar_parameters;
    let (converted, name_to_id) = convert_entries(&entries, path)?;

    let mut result = entries
        .iter()
        .zip(converted)
        .enumerate()
        .map(|(i, (entry, converted))| {
            let kind = match converted {
                Converted::Done(kind) => kind,
                Converted::Deferred(body) => lower_expression_body(i, body, &name_to_id, path)?,
            };
            Ok(ScalarParameter {
                id: EntityId(entry.id),
                name: entry.name.clone(),
                kind,
            })
        })
        .collect::<Result<Vec<_>, LoadError>>()?;

    result.sort_by_key(|p| p.id.0);
    reject_expression_cycles(&result, path)?;

    Ok(result)
}

// ── Private conversion helpers ────────────────────────────────────────────────

/// Run the per-entry checks and conversions in file order, returning each entry's
/// conversion and the file's complete name table.
fn convert_entries<'a>(
    entries: &'a [ScalarParameterJsonEntry],
    path: &Path,
) -> Result<(Vec<Converted<'a>>, HashMap<String, EntityId>), LoadError> {
    let mut seen_ids: HashSet<i32> = HashSet::with_capacity(entries.len());
    let mut name_to_id: HashMap<String, EntityId> = HashMap::with_capacity(entries.len());
    let mut converted: Vec<Converted<'a>> = Vec::with_capacity(entries.len());

    for (i, entry) in entries.iter().enumerate() {
        if !seen_ids.insert(entry.id) {
            return Err(LoadError::SchemaError {
                path: path.to_path_buf(),
                field: format!("scalar_parameters[{i}].id"),
                reason: SchemaReason::ScalarParameters(
                    ScalarParametersReason::DuplicateParameterId { id: entry.id },
                ),
            });
        }

        if entry.name.is_empty() {
            return Err(LoadError::SchemaError {
                path: path.to_path_buf(),
                field: format!("scalar_parameters[{i}].name"),
                reason: SchemaReason::ScalarParameters(ScalarParametersReason::EmptyName),
            });
        }
        if entry.name != entry.name.trim() {
            return Err(LoadError::SchemaError {
                path: path.to_path_buf(),
                field: format!("scalar_parameters[{i}].name"),
                reason: SchemaReason::ScalarParameters(
                    ScalarParametersReason::NameHasOuterWhitespace {
                        name: entry.name.clone(),
                    },
                ),
            });
        }

        if name_to_id
            .insert(entry.name.clone(), EntityId(entry.id))
            .is_some()
        {
            return Err(LoadError::SchemaError {
                path: path.to_path_buf(),
                field: format!("scalar_parameters[{i}].name"),
                reason: SchemaReason::ScalarParameters(ScalarParametersReason::DuplicateName {
                    name: entry.name.clone(),
                }),
            });
        }

        converted.push(convert_entry_to_kind(i, entry, path)?);
    }

    Ok((converted, name_to_id))
}

/// Lower an `"expression"` body against the file's full name table, so a body may
/// name a parameter declared after it.
fn lower_expression_body(
    i: usize,
    body: &str,
    name_to_id: &HashMap<String, EntityId>,
    path: &Path,
) -> Result<ParameterKind, LoadError> {
    lower_scalar_body(body, name_to_id)
        .map(|expression| ParameterKind::Expression { expression })
        .map_err(|diagnostic| LoadError::SchemaError {
            path: path.to_path_buf(),
            field: format!("scalar_parameters[{i}].expression"),
            reason: SchemaReason::Expression(Box::new(diagnostic.render(body))),
        })
}

/// Reject a reference cycle among `"expression"` parameters. `params` is sorted by
/// id, and both the node order and each node's children follow id, so the reported
/// cycle does not depend on declaration order.
fn reject_expression_cycles(params: &[ScalarParameter], path: &Path) -> Result<(), LoadError> {
    let expression_name = |id: EntityId| {
        params
            .binary_search_by_key(&id, |p| p.id)
            .ok()
            .and_then(|index| match &params[index].kind {
                ParameterKind::Expression { .. } => Some(params[index].name.as_str()),
                _ => None,
            })
    };
    let graph: Vec<(&str, Vec<&str>)> = params
        .iter()
        .filter_map(|p| match &p.kind {
            ParameterKind::Expression { expression } => {
                let children: BTreeSet<EntityId> = expression.params().collect();
                Some((
                    p.name.as_str(),
                    children.into_iter().filter_map(expression_name).collect(),
                ))
            }
            _ => None,
        })
        .collect();

    detect_cycles(&graph, CycleKind::ExpressionParameter).map_err(|reason| LoadError::SchemaError {
        path: path.to_path_buf(),
        field: "scalar_parameters".to_string(),
        reason: SchemaReason::Common(Box::new(reason)),
    })
}

/// Convert a single `ScalarParameterJsonEntry` into a `ParameterKind`,
/// performing all per-kind validations; an `"expression"` body is deferred.
fn convert_entry_to_kind<'a>(
    i: usize,
    entry: &'a ScalarParameterJsonEntry,
    path: &Path,
) -> Result<Converted<'a>, LoadError> {
    let own_field = entry.kind.payload_field();
    if let Some(stray) = PayloadField::ALL
        .into_iter()
        .find(|&field| field != own_field && field.is_present(entry))
    {
        let owners = RawParameterKind::ALL
            .into_iter()
            .filter(|kind| kind.payload_field() == stray)
            .map(RawParameterKind::as_str)
            .collect();
        return Err(LoadError::SchemaError {
            path: path.to_path_buf(),
            field: format!("scalar_parameters[{i}].{}", stray.as_str()),
            reason: SchemaReason::ScalarParameters(
                ScalarParametersReason::PayloadFieldForOtherKind {
                    field: stray.as_str(),
                    owners,
                    kind: entry.kind.as_str(),
                },
            ),
        });
    }

    let kind = match entry.kind {
        RawParameterKind::Constant => convert_constant(i, entry, path),
        RawParameterKind::PerStage => convert_per_stage(i, entry, path),
        RawParameterKind::Seasonal => convert_seasonal(i, entry, path),
        RawParameterKind::Computed => convert_computed(i, entry, path),
        RawParameterKind::PerStageBlock => convert_per_stage_block(i, entry, path),
        RawParameterKind::Expression => return expression_body(i, entry, path),
    };
    kind.map(Converted::Done)
}

/// The deferred body of an `"expression"` entry, validating its presence.
fn expression_body<'a>(
    i: usize,
    entry: &'a ScalarParameterJsonEntry,
    path: &Path,
) -> Result<Converted<'a>, LoadError> {
    entry
        .expression
        .as_deref()
        .map(Converted::Deferred)
        .ok_or_else(|| LoadError::SchemaError {
            path: path.to_path_buf(),
            field: format!("scalar_parameters[{i}].expression"),
            reason: SchemaReason::ScalarParameters(ScalarParametersReason::KindRequiresField {
                kind: "expression",
                field: "expression",
            }),
        })
}

/// Build a `ParameterKind::Constant` from an entry, validating field presence
/// and finiteness.
fn convert_constant(
    i: usize,
    entry: &ScalarParameterJsonEntry,
    path: &Path,
) -> Result<ParameterKind, LoadError> {
    let value = entry.value.ok_or_else(|| LoadError::SchemaError {
        path: path.to_path_buf(),
        field: format!("scalar_parameters[{i}].value"),
        reason: SchemaReason::ScalarParameters(ScalarParametersReason::KindRequiresField {
            kind: "constant",
            field: "value",
        }),
    })?;
    if !value.is_finite() {
        return Err(LoadError::SchemaError {
            path: path.to_path_buf(),
            field: format!("scalar_parameters[{i}].value"),
            reason: SchemaReason::Common(Box::new(CommonReason::ValueNotFinite { value })),
        });
    }
    Ok(ParameterKind::Constant { value })
}

/// Build a `ParameterKind::PerStage`, rejecting non-finite values and a
/// `stage_id` set that is not a duplicate-free contiguous range from 0.
fn convert_per_stage(
    i: usize,
    entry: &ScalarParameterJsonEntry,
    path: &Path,
) -> Result<ParameterKind, LoadError> {
    let pairs = entry
        .values
        .as_deref()
        .ok_or_else(|| LoadError::SchemaError {
            path: path.to_path_buf(),
            field: format!("scalar_parameters[{i}].values"),
            reason: SchemaReason::ScalarParameters(ScalarParametersReason::KindRequiresField {
                kind: "per_stage",
                field: "values",
            }),
        })?;

    if pairs.is_empty() {
        return Err(LoadError::SchemaError {
            path: path.to_path_buf(),
            field: format!("scalar_parameters[{i}].values"),
            reason: SchemaReason::ScalarParameters(ScalarParametersReason::KindRequiresEntry {
                kind: "per_stage",
            }),
        });
    }

    let mut sorted: Vec<(i32, f64)> = pairs.to_vec();
    sorted.sort_by_key(|(k, _)| *k);

    for window in sorted.windows(2) {
        if window[0].0 == window[1].0 {
            return Err(LoadError::SchemaError {
                path: path.to_path_buf(),
                field: format!("scalar_parameters[{i}].values"),
                reason: SchemaReason::ScalarParameters(
                    ScalarParametersReason::DuplicateStageValue {
                        stage_id: window[0].0,
                    },
                ),
            });
        }
    }

    for (expected, &(actual, _)) in sorted.iter().enumerate() {
        let expected_i32 = i32::try_from(expected).unwrap_or(i32::MAX);
        if actual != expected_i32 {
            return Err(LoadError::SchemaError {
                path: path.to_path_buf(),
                field: format!("scalar_parameters[{i}].values"),
                reason: SchemaReason::ScalarParameters(
                    ScalarParametersReason::StageValuesNotContiguous {
                        expected: expected_i32,
                        actual,
                    },
                ),
            });
        }
    }

    for &(stage_id, v) in &sorted {
        if !v.is_finite() {
            return Err(LoadError::SchemaError {
                path: path.to_path_buf(),
                field: format!("scalar_parameters[{i}].values"),
                reason: SchemaReason::ScalarParameters(
                    ScalarParametersReason::StageValueNotFinite { stage_id, value: v },
                ),
            });
        }
    }

    Ok(ParameterKind::PerStage {
        values: sorted.into_iter().map(|(_, v)| v).collect(),
    })
}

/// Build a `ParameterKind::Seasonal`, rejecting non-finite values and duplicate
/// `season_id` keys.
fn convert_seasonal(
    i: usize,
    entry: &ScalarParameterJsonEntry,
    path: &Path,
) -> Result<ParameterKind, LoadError> {
    let pairs = entry
        .values
        .as_deref()
        .ok_or_else(|| LoadError::SchemaError {
            path: path.to_path_buf(),
            field: format!("scalar_parameters[{i}].values"),
            reason: SchemaReason::ScalarParameters(ScalarParametersReason::KindRequiresField {
                kind: "seasonal",
                field: "values",
            }),
        })?;

    if pairs.is_empty() {
        return Err(LoadError::SchemaError {
            path: path.to_path_buf(),
            field: format!("scalar_parameters[{i}].values"),
            reason: SchemaReason::ScalarParameters(ScalarParametersReason::KindRequiresEntry {
                kind: "seasonal",
            }),
        });
    }

    // Reject duplicate season_ids explicitly: new_seasonal silently dedups, but a
    // duplicate in a user-authored file is an error, not a value to drop.
    let mut seen_seasons: HashSet<i32> = HashSet::new();
    for &(season_id, v) in pairs {
        if !seen_seasons.insert(season_id) {
            return Err(LoadError::SchemaError {
                path: path.to_path_buf(),
                field: format!("scalar_parameters[{i}].values"),
                reason: SchemaReason::ScalarParameters(
                    ScalarParametersReason::DuplicateSeasonValue { season_id },
                ),
            });
        }
        if !v.is_finite() {
            return Err(LoadError::SchemaError {
                path: path.to_path_buf(),
                field: format!("scalar_parameters[{i}].values"),
                reason: SchemaReason::ScalarParameters(
                    ScalarParametersReason::SeasonValueNotFinite {
                        season_id,
                        value: v,
                    },
                ),
            });
        }
    }

    Ok(ParameterKind::new_seasonal(pairs.to_vec()))
}

/// Build a `ParameterKind::Computed` from an entry.
///
/// Validates that `"computed_spec"` is present.
fn convert_computed(
    i: usize,
    entry: &ScalarParameterJsonEntry,
    path: &Path,
) -> Result<ParameterKind, LoadError> {
    let computed_spec = entry.computed_spec.ok_or_else(|| LoadError::SchemaError {
        path: path.to_path_buf(),
        field: format!("scalar_parameters[{i}].computed_spec"),
        reason: SchemaReason::ScalarParameters(ScalarParametersReason::KindRequiresField {
            kind: "computed",
            field: "computed_spec",
        }),
    })?;
    Ok(ParameterKind::Computed { computed_spec })
}

/// Build a `ParameterKind::PerStageBlock`, rejecting non-finite values and a
/// duplicate `(stage_id, block_id)` pair. Per-stage block-count coverage is
/// validated later, at resolution, not here — parse time has no block counts.
fn convert_per_stage_block(
    i: usize,
    entry: &ScalarParameterJsonEntry,
    path: &Path,
) -> Result<ParameterKind, LoadError> {
    let triples = entry
        .block_values
        .as_deref()
        .ok_or_else(|| LoadError::SchemaError {
            path: path.to_path_buf(),
            field: format!("scalar_parameters[{i}].block_values"),
            reason: SchemaReason::ScalarParameters(ScalarParametersReason::KindRequiresField {
                kind: "per_stage_block",
                field: "block_values",
            }),
        })?;

    if triples.is_empty() {
        return Err(LoadError::SchemaError {
            path: path.to_path_buf(),
            field: format!("scalar_parameters[{i}].block_values"),
            reason: SchemaReason::ScalarParameters(ScalarParametersReason::KindRequiresEntry {
                kind: "per_stage_block",
            }),
        });
    }

    let mut sorted: Vec<(i32, i32, f64)> = triples.to_vec();
    sorted.sort_by_key(|&(stage_id, block_id, _)| (stage_id, block_id));

    for window in sorted.windows(2) {
        if window[0].0 == window[1].0 && window[0].1 == window[1].1 {
            return Err(LoadError::SchemaError {
                path: path.to_path_buf(),
                field: format!("scalar_parameters[{i}].block_values"),
                reason: SchemaReason::ScalarParameters(
                    ScalarParametersReason::DuplicateStageBlockValue {
                        stage_id: window[0].0,
                        block_id: window[0].1,
                    },
                ),
            });
        }
    }

    for &(stage_id, block_id, v) in &sorted {
        if !v.is_finite() {
            return Err(LoadError::SchemaError {
                path: path.to_path_buf(),
                field: format!("scalar_parameters[{i}].block_values"),
                reason: SchemaReason::ScalarParameters(
                    ScalarParametersReason::StageBlockValueNotFinite {
                        stage_id,
                        block_id,
                        value: v,
                    },
                ),
            });
        }
    }

    Ok(ParameterKind::PerStageBlock { values: sorted })
}

// ── Unit tests ────────────────────────────────────────────────────────────────

#[cfg(test)]
#[allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::panic,
    clippy::too_many_lines,
    clippy::unwrap_used
)]
mod tests {
    use super::*;
    use crate::test_support::write_json;
    use novomodelo_core::ScalarExpr;

    fn schema_error(json: &str) -> (String, String) {
        let tmp = write_json(json);
        let err = parse_scalar_parameters_json(tmp.path()).unwrap_err();
        match &err {
            LoadError::SchemaError { field, .. } => (field.clone(), err.schema_message().unwrap()),
            other => panic!("expected SchemaError, got: {other:?}"),
        }
    }

    fn expression_body_error(body: &str) -> (String, String) {
        let json = format!(
            r#"{{ "scalar_parameters": [
                {{ "id": 1, "name": "a", "kind": "constant", "value": 2.0 }},
                {{ "id": 2, "name": "e", "kind": "expression", "expression": "{body}" }}
            ] }}"#
        );
        schema_error(&json)
    }

    // ── Test 1: happy path — all four variants ─────────────────────────────────

    /// A file containing one entry of each kind round-trips correctly.
    #[test]
    fn scalar_parameters_json_happy_path_all_four_variants() {
        let json = r#"{
            "scalar_parameters": [
                { "id": 1, "name": "const_p", "kind": "constant", "value": 3.6 },
                { "id": 2, "name": "stage_p", "kind": "per_stage",
                  "values": [[0, 1.0], [1, 2.0], [2, 3.0]] },
                { "id": 3, "name": "season_p", "kind": "seasonal",
                  "values": [[2, 0.8], [1, 1.2]] },
                { "id": 4, "name": "computed_p", "kind": "computed",
                  "computed_spec": { "tag": "equivalent_productivity", "hydro_id": 7 } }
            ]
        }"#;
        let tmp = write_json(json);
        let params = parse_scalar_parameters_json(tmp.path()).unwrap();

        assert_eq!(params.len(), 4);
        // Sorted by id ascending.
        assert_eq!(params[0].id, EntityId(1));
        assert_eq!(params[0].kind, ParameterKind::Constant { value: 3.6 });

        assert_eq!(params[1].id, EntityId(2));
        assert_eq!(
            params[1].kind,
            ParameterKind::PerStage {
                values: vec![1.0, 2.0, 3.0]
            }
        );

        assert_eq!(params[2].id, EntityId(3));
        // new_seasonal sorts ascending by season_id.
        assert_eq!(
            params[2].kind,
            ParameterKind::Seasonal {
                values: vec![(1, 1.2), (2, 0.8)]
            }
        );

        assert_eq!(params[3].id, EntityId(4));
        assert_eq!(
            params[3].kind,
            ParameterKind::Computed {
                computed_spec: ComputedParameter::EquivalentProductivity {
                    hydro_id: EntityId(7)
                }
            }
        );
    }

    // ── Test 2: duplicate id rejected ─────────────────────────────────────────

    #[test]
    fn scalar_parameters_json_rejects_duplicate_id() {
        let json = r#"{
            "scalar_parameters": [
                { "id": 1, "name": "a", "kind": "constant", "value": 3.6 },
                { "id": 1, "name": "b", "kind": "constant", "value": 4.0 }
            ]
        }"#;
        let tmp = write_json(json);
        let err = parse_scalar_parameters_json(tmp.path()).unwrap_err();
        match &err {
            LoadError::SchemaError { .. } => {
                let message = err.schema_message().unwrap();
                assert!(
                    message.contains("duplicate id"),
                    "message should contain 'duplicate id', got: {message}"
                );
            }
            other => panic!("expected SchemaError, got: {other:?}"),
        }
    }

    // ── Test 3: duplicate name rejected ───────────────────────────────────────

    #[test]
    fn scalar_parameters_json_rejects_duplicate_name() {
        let json = r#"{
            "scalar_parameters": [
                { "id": 1, "name": "rho_eq_h1", "kind": "constant", "value": 3.6 },
                { "id": 2, "name": "rho_eq_h1", "kind": "constant", "value": 4.0 }
            ]
        }"#;
        let tmp = write_json(json);
        let err = parse_scalar_parameters_json(tmp.path()).unwrap_err();
        match &err {
            LoadError::SchemaError { .. } => {
                let message = err.schema_message().unwrap();
                assert!(
                    message.contains("duplicate name"),
                    "message should contain 'duplicate name', got: {message}"
                );
            }
            other => panic!("expected SchemaError, got: {other:?}"),
        }
    }

    // ── Test 4: empty name rejected ────────────────────────────────────────────

    #[test]
    fn scalar_parameters_json_rejects_empty_name() {
        let json = r#"{
            "scalar_parameters": [
                { "id": 1, "name": "", "kind": "constant", "value": 3.6 }
            ]
        }"#;
        let tmp = write_json(json);
        let err = parse_scalar_parameters_json(tmp.path()).unwrap_err();
        match &err {
            LoadError::SchemaError { field, .. } => {
                let message = err.schema_message().unwrap();
                assert!(
                    field.contains("name"),
                    "field should contain 'name', got: {field}"
                );
                assert!(
                    message.contains("empty"),
                    "message should mention 'empty', got: {message}"
                );
            }
            other => panic!("expected SchemaError, got: {other:?}"),
        }
    }

    // ── Test 5: whitespace name rejected ──────────────────────────────────────

    #[test]
    fn scalar_parameters_json_rejects_whitespace_name() {
        let json = r#"{
            "scalar_parameters": [
                { "id": 1, "name": " rho ", "kind": "constant", "value": 3.6 }
            ]
        }"#;
        let tmp = write_json(json);
        let err = parse_scalar_parameters_json(tmp.path()).unwrap_err();
        match err {
            LoadError::SchemaError { field, .. } => {
                assert!(
                    field.contains("name"),
                    "field should contain 'name', got: {field}"
                );
            }
            other => panic!("expected SchemaError, got: {other:?}"),
        }
    }

    // ── Test 6: seasonal duplicate keys rejected ───────────────────────────────

    #[test]
    fn scalar_parameters_json_rejects_seasonal_duplicate_keys() {
        let json = r#"{
            "scalar_parameters": [
                { "id": 1, "name": "s", "kind": "seasonal",
                  "values": [[1, 0.5], [1, 0.6]] }
            ]
        }"#;
        let tmp = write_json(json);
        let err = parse_scalar_parameters_json(tmp.path()).unwrap_err();
        match &err {
            LoadError::SchemaError { .. } => {
                let message = err.schema_message().unwrap();
                assert!(
                    message.contains("duplicate season_id"),
                    "message should contain 'duplicate season_id', got: {message}"
                );
            }
            other => panic!("expected SchemaError, got: {other:?}"),
        }
    }

    // ── Test 7: per_stage non-contiguous keys rejected ─────────────────────────

    #[test]
    fn scalar_parameters_json_rejects_per_stage_non_contiguous_keys() {
        let json = r#"{
            "scalar_parameters": [
                { "id": 1, "name": "p", "kind": "per_stage",
                  "values": [[0, 1.0], [2, 2.0]] }
            ]
        }"#;
        let tmp = write_json(json);
        let err = parse_scalar_parameters_json(tmp.path()).unwrap_err();
        match &err {
            LoadError::SchemaError { .. } => {
                let message = err.schema_message().unwrap();
                assert!(
                    message.contains("contiguous") || message.contains("non-contiguous"),
                    "message should mention contiguity, got: {message}"
                );
            }
            other => panic!("expected SchemaError, got: {other:?}"),
        }
    }

    // ── Test 8: per_stage duplicate keys rejected ──────────────────────────────

    #[test]
    fn scalar_parameters_json_rejects_per_stage_duplicate_keys() {
        let json = r#"{
            "scalar_parameters": [
                { "id": 1, "name": "p", "kind": "per_stage",
                  "values": [[0, 1.0], [0, 2.0], [1, 3.0]] }
            ]
        }"#;
        let tmp = write_json(json);
        let err = parse_scalar_parameters_json(tmp.path()).unwrap_err();
        match &err {
            LoadError::SchemaError { .. } => {
                let message = err.schema_message().unwrap();
                assert!(
                    message.contains("duplicate stage_id"),
                    "message should contain 'duplicate stage_id', got: {message}"
                );
            }
            other => panic!("expected SchemaError, got: {other:?}"),
        }
    }

    // ── Test 9: non-finite value rejected ─────────────────────────────────────

    #[test]
    fn scalar_parameters_json_rejects_non_finite_value() {
        // JSON syntax cannot express NaN, so serde_json can never hand a NaN to
        // this path. To cover the runtime check anyway (in case a future JSON
        // extension passes NaN through), we call the conversion function directly.
        let result = convert_constant(
            0,
            &ScalarParameterJsonEntry {
                id: 1,
                name: "p".to_string(),
                kind: RawParameterKind::Constant,
                value: Some(f64::NAN),
                values: None,
                computed_spec: None,
                block_values: None,
                expression: None,
            },
            std::path::Path::new("/test.json"),
        );
        assert!(result.is_err(), "NaN constant value should be rejected");
        let err = result.unwrap_err();
        match &err {
            LoadError::SchemaError { .. } => {
                let message = err.schema_message().unwrap();
                assert!(
                    message.contains("finite"),
                    "message should mention 'finite', got: {message}"
                );
            }
            other => panic!("expected SchemaError, got: {other:?}"),
        }
    }

    // ── Test 10: unknown field (`values_source`) rejected ──────────────────────

    #[test]
    fn scalar_parameters_json_rejects_unknown_field() {
        let json = r#"{
            "scalar_parameters": [
                { "id": 1, "name": "a", "kind": "constant", "value": 3.6,
                  "values_source": "sidecar" }
            ]
        }"#;
        let tmp = write_json(json);
        let err = parse_scalar_parameters_json(tmp.path()).unwrap_err();
        // deny_unknown_fields causes serde_json to return a parse error
        // whose message contains the unknown field name.
        match err {
            LoadError::ParseError { detail, .. } => {
                let message = detail.to_string();
                assert!(
                    message.contains("values_source") || message.contains("unknown field"),
                    "message should mention 'values_source' or 'unknown field', got: {message}"
                );
            }
            other => panic!("expected ParseError for unknown field, got: {other:?}"),
        }
    }

    // ── Test 11: declaration-order invariance ──────────────────────────────────

    /// Entries declared in id order [3, 1, 2] must be returned sorted [1, 2, 3].
    #[test]
    fn scalar_parameters_json_normalizes_declaration_order() {
        let json = r#"{
            "scalar_parameters": [
                { "id": 3, "name": "third", "kind": "constant", "value": 3.0 },
                { "id": 1, "name": "first",  "kind": "constant", "value": 1.0 },
                { "id": 2, "name": "second", "kind": "constant", "value": 2.0 }
            ]
        }"#;
        let tmp = write_json(json);
        let params = parse_scalar_parameters_json(tmp.path()).unwrap();

        assert_eq!(params.len(), 3);
        assert_eq!(params[0].id, EntityId(1));
        assert_eq!(params[1].id, EntityId(2));
        assert_eq!(params[2].id, EntityId(3));
    }

    // ── Test 12: per_stage empty values rejected ───────────────────────────────

    #[test]
    fn scalar_parameters_json_rejects_per_stage_empty_values() {
        let json = r#"{
            "scalar_parameters": [
                { "id": 1, "name": "p", "kind": "per_stage", "values": [] }
            ]
        }"#;
        let tmp = write_json(json);
        let err = parse_scalar_parameters_json(tmp.path()).unwrap_err();
        match &err {
            LoadError::SchemaError { .. } => {
                let message = err.schema_message().unwrap();
                assert!(
                    message.contains("at least one entry"),
                    "message should mention 'at least one entry', got: {message}"
                );
            }
            other => panic!("expected SchemaError, got: {other:?}"),
        }
    }

    // ── Test 13: seasonal empty values rejected ────────────────────────────────

    #[test]
    fn scalar_parameters_json_rejects_seasonal_empty_values() {
        let json = r#"{
            "scalar_parameters": [
                { "id": 1, "name": "s", "kind": "seasonal", "values": [] }
            ]
        }"#;
        let tmp = write_json(json);
        let err = parse_scalar_parameters_json(tmp.path()).unwrap_err();
        match &err {
            LoadError::SchemaError { .. } => {
                let message = err.schema_message().unwrap();
                assert!(
                    message.contains("at least one entry"),
                    "message should mention 'at least one entry', got: {message}"
                );
            }
            other => panic!("expected SchemaError, got: {other:?}"),
        }
    }

    // ── per_stage_block: happy path ────────────────────────────────────────────

    #[test]
    fn scalar_parameters_json_parses_per_stage_block() {
        let json = r#"{
            "scalar_parameters": [
                { "id": 1, "name": "block_p", "kind": "per_stage_block",
                  "block_values": [[0, 0, 1.0], [0, 1, 2.0]] }
            ]
        }"#;
        let tmp = write_json(json);
        let params = parse_scalar_parameters_json(tmp.path()).unwrap();

        assert_eq!(params.len(), 1);
        assert_eq!(params[0].id, EntityId(1));
        assert_eq!(
            params[0].kind,
            ParameterKind::PerStageBlock {
                values: vec![(0, 0, 1.0), (0, 1, 2.0)]
            }
        );
    }

    // ── per_stage_block: triples stored sorted ─────────────────────────────────

    #[test]
    fn scalar_parameters_json_per_stage_block_sorts_triples() {
        let json = r#"{
            "scalar_parameters": [
                { "id": 1, "name": "block_p", "kind": "per_stage_block",
                  "block_values": [[1, 0, 3.0], [0, 1, 2.0], [0, 0, 1.0]] }
            ]
        }"#;
        let tmp = write_json(json);
        let params = parse_scalar_parameters_json(tmp.path()).unwrap();
        assert_eq!(
            params[0].kind,
            ParameterKind::PerStageBlock {
                values: vec![(0, 0, 1.0), (0, 1, 2.0), (1, 0, 3.0)]
            }
        );
    }

    // ── per_stage_block: duplicate pair rejected ───────────────────────────────

    #[test]
    fn scalar_parameters_json_rejects_per_stage_block_duplicate_pair() {
        let json = r#"{
            "scalar_parameters": [
                { "id": 1, "name": "b", "kind": "per_stage_block",
                  "block_values": [[0, 0, 1.0], [0, 0, 2.0]] }
            ]
        }"#;
        let tmp = write_json(json);
        let err = parse_scalar_parameters_json(tmp.path()).unwrap_err();
        match &err {
            LoadError::SchemaError { .. } => {
                let message = err.schema_message().unwrap();
                assert!(
                    message.contains("duplicate"),
                    "message should contain 'duplicate', got: {message}"
                );
            }
            other => panic!("expected SchemaError, got: {other:?}"),
        }
    }

    // ── per_stage_block: block_values on a non-block kind rejected ──────────────

    #[test]
    fn scalar_parameters_json_rejects_block_values_on_wrong_kind() {
        let json = r#"{
            "scalar_parameters": [
                { "id": 1, "name": "c", "kind": "constant", "value": 3.6,
                  "block_values": [[0, 0, 1.0]] }
            ]
        }"#;
        let tmp = write_json(json);
        let err = parse_scalar_parameters_json(tmp.path()).unwrap_err();
        match &err {
            LoadError::SchemaError { field, .. } => {
                let message = err.schema_message().unwrap();
                assert!(
                    field.contains("block_values"),
                    "field should contain 'block_values', got: {field}"
                );
                assert!(
                    message.contains("per_stage_block"),
                    "message should mention 'per_stage_block', got: {message}"
                );
            }
            other => panic!("expected SchemaError, got: {other:?}"),
        }
    }

    // ── per_stage_block: block_values absent rejected ──────────────────────────

    #[test]
    fn scalar_parameters_json_rejects_per_stage_block_missing_block_values() {
        let json = r#"{
            "scalar_parameters": [
                { "id": 1, "name": "b", "kind": "per_stage_block" }
            ]
        }"#;
        let tmp = write_json(json);
        let err = parse_scalar_parameters_json(tmp.path()).unwrap_err();
        match &err {
            LoadError::SchemaError { field, .. } => {
                let message = err.schema_message().unwrap();
                assert!(
                    field.contains("block_values"),
                    "field should contain 'block_values', got: {field}"
                );
                assert!(
                    message.contains("requires"),
                    "message should mention 'requires', got: {message}"
                );
            }
            other => panic!("expected SchemaError, got: {other:?}"),
        }
    }

    // ── kind: unlisted kind rejected ───────────────────────────────────────────

    #[test]
    fn scalar_parameters_json_rejects_unknown_kind_naming_every_kind() {
        let json = r#"{
            "scalar_parameters": [
                { "id": 1, "name": "p", "kind": "bogus", "value": 1.0 }
            ]
        }"#;
        let tmp = write_json(json);
        let err = parse_scalar_parameters_json(tmp.path()).unwrap_err();
        match err {
            LoadError::ParseError { detail, .. } => {
                let message = detail.to_string();
                assert!(
                    message.contains("`bogus`"),
                    "message should name `bogus`, got: {message}"
                );
                for kind in RawParameterKind::ALL {
                    let spelling = kind.as_str();
                    assert!(
                        message.contains(&format!("`{spelling}`")),
                        "message should name `{spelling}`, got: {message}"
                    );
                }
                let (_, expected) = message
                    .split_once("expected one of")
                    .unwrap_or_else(|| panic!("no `expected one of` in: {message}"));
                assert_eq!(
                    expected.matches('`').count() / 2,
                    RawParameterKind::ALL.len(),
                    "every deserializable kind must be in RawParameterKind::ALL, got: {message}"
                );
            }
            other => panic!("expected ParseError for an unlisted kind, got: {other:?}"),
        }
    }

    // ── kind: as_str matches the JSON spelling ─────────────────────────────────

    #[test]
    fn raw_parameter_kind_as_str_is_its_json_spelling() {
        for kind in RawParameterKind::ALL {
            let parsed: RawParameterKind =
                serde_json::from_str(&format!("\"{}\"", kind.as_str())).unwrap();
            assert_eq!(parsed, kind);
        }
    }

    // ── kind "expression" ──────────────────────────────────────────────────────

    #[test]
    fn scalar_parameters_json_loads_an_expression_parameter() {
        let json = r#"{
            "scalar_parameters": [
                { "id": 1, "name": "a", "kind": "constant", "value": 2.5 },
                { "id": 2, "name": "b", "kind": "per_stage", "values": [[0, 1.0], [1, 2.0]] },
                { "id": 3, "name": "e", "kind": "expression", "expression": "@a * @b" }
            ]
        }"#;
        let tmp = write_json(json);
        let params = parse_scalar_parameters_json(tmp.path()).unwrap();

        assert_eq!(params.len(), 3);
        assert_eq!(params[2].id, EntityId(3));
        assert_eq!(params[2].name, "e");
        assert_eq!(
            params[2].kind,
            ParameterKind::Expression {
                expression: ScalarExpr::param(EntityId(1)) * ScalarExpr::param(EntityId(2))
            }
        );
    }

    #[test]
    fn scalar_parameters_json_expression_may_reference_a_later_declaration() {
        let json = r#"{
            "scalar_parameters": [
                { "id": 3, "name": "e", "kind": "expression", "expression": "@a + 1" },
                { "id": 1, "name": "a", "kind": "constant", "value": 2.0 }
            ]
        }"#;
        let tmp = write_json(json);
        let params = parse_scalar_parameters_json(tmp.path()).unwrap();

        assert_eq!(params[0].id, EntityId(1));
        assert_eq!(params[1].id, EntityId(3));
        assert_eq!(
            params[1].kind,
            ParameterKind::Expression {
                expression: ScalarExpr::param(EntityId(1)) + ScalarExpr::literal(1.0)
            }
        );
    }

    #[test]
    fn scalar_parameters_json_rejects_an_expression_kind_without_a_body() {
        let (field, message) = schema_error(
            r#"{ "scalar_parameters": [ { "id": 1, "name": "e", "kind": "expression" } ] }"#,
        );
        assert_eq!(field, "scalar_parameters[0].expression");
        assert_eq!(
            message,
            r#""expression" kind requires an "expression" field"#
        );
    }

    #[test]
    fn scalar_parameters_json_rejects_an_lp_variable_in_an_expression_body() {
        let body = "@a * thermal_generation(1)";
        let (field, message) = expression_body_error(body);
        assert_eq!(field, "scalar_parameters[1].expression");
        let Some((fragment, _)) = message
            .strip_prefix('`')
            .and_then(|rest| rest.split_once('`'))
        else {
            panic!("message does not start with a quoted fragment: {message}");
        };
        assert!(
            !fragment.is_empty() && body.contains(fragment),
            "quoted fragment {fragment:?} is not part of {body:?}"
        );
        assert!(
            message.contains("an LP variable cannot appear in a scalar-parameter expression"),
            "got: {message}"
        );
    }

    #[test]
    fn scalar_parameters_json_rejects_a_relation_in_an_expression_body() {
        let (field, message) = expression_body_error("@a <= 3");
        assert_eq!(field, "scalar_parameters[1].expression");
        assert!(
            message.contains("cannot contain a relational operator"),
            "got: {message}"
        );
    }

    #[test]
    fn scalar_parameters_json_rejects_a_name_that_is_not_a_parameter_of_this_file() {
        let (field, message) = expression_body_error("@missing + 1");
        assert_eq!(field, "scalar_parameters[1].expression");
        assert!(
            message.contains(r#"unknown scalar parameter "@missing""#),
            "got: {message}"
        );
    }

    #[test]
    fn scalar_parameters_json_rejects_a_literal_division_by_zero_in_an_expression_body() {
        let (field, message) = expression_body_error("@a / 0");
        assert_eq!(field, "scalar_parameters[1].expression");
        assert!(message.contains("division by zero"), "got: {message}");
    }

    #[test]
    fn scalar_parameters_json_rejects_a_self_referencing_expression() {
        let (field, message) = schema_error(
            r#"{ "scalar_parameters": [
                { "id": 1, "name": "e", "kind": "expression", "expression": "@e + 1" }
            ] }"#,
        );
        assert_eq!(field, "scalar_parameters");
        assert_eq!(
            message,
            "expression-parameter reference cycle detected: e -> e"
        );
    }

    #[test]
    fn scalar_parameters_json_reports_the_same_cycle_in_any_declaration_order() {
        let p = r#"{ "id": 1, "name": "p", "kind": "expression", "expression": "@q" }"#;
        let q = r#"{ "id": 2, "name": "q", "kind": "expression", "expression": "@p" }"#;
        let in_order = schema_error(&format!(r#"{{ "scalar_parameters": [{p}, {q}] }}"#));
        let reversed = schema_error(&format!(r#"{{ "scalar_parameters": [{q}, {p}] }}"#));
        assert_eq!(
            in_order,
            (
                "scalar_parameters".to_string(),
                "expression-parameter reference cycle detected: p -> q -> p".to_string()
            )
        );
        assert_eq!(reversed, in_order);
    }

    #[test]
    fn scalar_parameters_json_reports_entry_errors_before_expression_errors() {
        let (field, message) = schema_error(
            r#"{ "scalar_parameters": [
                { "id": 1, "name": "e", "kind": "expression", "expression": "@missing" },
                { "id": 1, "name": "f", "kind": "constant", "value": 1.0 }
            ] }"#,
        );
        assert_eq!(field, "scalar_parameters[1].id");
        assert_eq!(message, "duplicate id 1");
    }

    #[test]
    fn scalar_parameters_json_site_messages_are_unchanged() {
        let cases: [(&str, &str, &str); 15] = [
            (
                r#"{ "id": 1, "name": "", "kind": "constant", "value": 1.0 }"#,
                "scalar_parameters[0].name",
                "name must not be empty",
            ),
            (
                r#"{ "id": 1, "name": " p", "kind": "constant", "value": 1.0 }"#,
                "scalar_parameters[0].name",
                r#"name must not have leading or trailing whitespace, got " p""#,
            ),
            (
                r#"{ "id": 1, "name": "p", "kind": "constant", "value": 1.0 },
                   { "id": 2, "name": "p", "kind": "constant", "value": 1.0 }"#,
                "scalar_parameters[1].name",
                r#"duplicate name "p""#,
            ),
            (
                r#"{ "id": 1, "name": "p", "kind": "constant" }"#,
                "scalar_parameters[0].value",
                r#""constant" kind requires a "value" field"#,
            ),
            (
                r#"{ "id": 1, "name": "p", "kind": "per_stage" }"#,
                "scalar_parameters[0].values",
                r#""per_stage" kind requires a "values" field"#,
            ),
            (
                r#"{ "id": 1, "name": "p", "kind": "per_stage", "values": [] }"#,
                "scalar_parameters[0].values",
                r#""per_stage" kind requires at least one entry"#,
            ),
            (
                r#"{ "id": 1, "name": "p", "kind": "per_stage", "values": [[0, 1.0], [0, 2.0]] }"#,
                "scalar_parameters[0].values",
                "duplicate stage_id 0 in per_stage values",
            ),
            (
                r#"{ "id": 1, "name": "p", "kind": "per_stage", "values": [[0, 1.0], [2, 2.0]] }"#,
                "scalar_parameters[0].values",
                "per_stage values must have contiguous stage_ids starting at 0; expected \
                 stage_id 1 but got 2",
            ),
            (
                r#"{ "id": 1, "name": "p", "kind": "seasonal" }"#,
                "scalar_parameters[0].values",
                r#""seasonal" kind requires a "values" field"#,
            ),
            (
                r#"{ "id": 1, "name": "p", "kind": "seasonal", "values": [] }"#,
                "scalar_parameters[0].values",
                r#""seasonal" kind requires at least one entry"#,
            ),
            (
                r#"{ "id": 1, "name": "p", "kind": "seasonal", "values": [[3, 1.0], [3, 2.0]] }"#,
                "scalar_parameters[0].values",
                "duplicate season_id 3 in seasonal values",
            ),
            (
                r#"{ "id": 1, "name": "p", "kind": "computed" }"#,
                "scalar_parameters[0].computed_spec",
                r#""computed" kind requires a "computed_spec" field"#,
            ),
            (
                r#"{ "id": 1, "name": "p", "kind": "per_stage_block" }"#,
                "scalar_parameters[0].block_values",
                r#""per_stage_block" kind requires a "block_values" field"#,
            ),
            (
                r#"{ "id": 1, "name": "p", "kind": "per_stage_block", "block_values": [] }"#,
                "scalar_parameters[0].block_values",
                r#""per_stage_block" kind requires at least one entry"#,
            ),
            (
                r#"{ "id": 1, "name": "p", "kind": "per_stage_block",
                     "block_values": [[1, 2, 1.0], [1, 2, 2.0]] }"#,
                "scalar_parameters[0].block_values",
                "duplicate (stage_id, block_id) pair (1, 2) in per_stage_block values",
            ),
        ];
        for (entries, expected_field, expected_message) in cases {
            let (field, message) =
                schema_error(&format!(r#"{{ "scalar_parameters": [{entries}] }}"#));
            assert_eq!(field, expected_field);
            assert_eq!(message, expected_message);
        }
    }

    // ── kind-to-payload table ──────────────────────────────────────────────────

    fn payload_json(field: PayloadField) -> &'static str {
        match field {
            PayloadField::Value => r#""value": 1.0"#,
            PayloadField::Values => r#""values": [[0, 1.0]]"#,
            PayloadField::ComputedSpec => {
                r#""computed_spec": {"tag": "min_storage", "hydro_id": 1}"#
            }
            PayloadField::BlockValues => r#""block_values": [[0, 0, 1.0]]"#,
            PayloadField::Expression => r#""expression": "@x""#,
        }
    }

    #[test]
    fn scalar_parameters_json_rejects_a_foreign_payload_field_on_every_kind() {
        let mut messages = Vec::new();
        for kind in RawParameterKind::ALL {
            let own = kind.payload_field();
            for foreign in PayloadField::ALL.into_iter().filter(|&f| f != own) {
                let json = format!(
                    r#"{{ "scalar_parameters": [
                        {{ "id": 1, "name": "p", "kind": "{}", {}, {} }}
                    ] }}"#,
                    kind.as_str(),
                    payload_json(own),
                    payload_json(foreign)
                );
                let tmp = write_json(&json);
                let err = parse_scalar_parameters_json(tmp.path()).unwrap_err();
                let owners = RawParameterKind::ALL
                    .into_iter()
                    .filter(|k| k.payload_field() == foreign)
                    .map(|k| format!("\"{}\"", k.as_str()))
                    .collect::<Vec<_>>()
                    .join(" or ");
                match &err {
                    LoadError::SchemaError { field, .. } => {
                        let message = err.schema_message().unwrap();
                        assert_eq!(*field, format!("scalar_parameters[0].{}", foreign.as_str()));
                        assert_eq!(
                            message,
                            format!(
                                "\"{}\" is only valid for kind {owners}, not \"{}\"",
                                foreign.as_str(),
                                kind.as_str()
                            )
                        );
                        messages.push(message);
                    }
                    other => panic!(
                        "expected SchemaError for {} on {}, got: {other:?}",
                        foreign.as_str(),
                        kind.as_str()
                    ),
                }
            }
        }
        assert_eq!(
            messages.len(),
            RawParameterKind::ALL.len() * (PayloadField::ALL.len() - 1)
        );
        for literal in [
            r#""values" is only valid for kind "per_stage" or "seasonal", not "constant""#,
            r#""block_values" is only valid for kind "per_stage_block", not "constant""#,
            r#""expression" is only valid for kind "expression", not "constant""#,
        ] {
            assert!(
                messages.iter().any(|m| m == literal),
                "missing {literal} among {messages:?}"
            );
        }
    }

    #[test]
    fn scalar_parameters_json_reports_a_stray_field_before_a_missing_own_field() {
        let json = r#"{
            "scalar_parameters": [
                { "id": 1, "name": "c", "kind": "constant", "values": [[0, 1.0]] }
            ]
        }"#;
        let tmp = write_json(json);
        let err = parse_scalar_parameters_json(tmp.path()).unwrap_err();
        match &err {
            LoadError::SchemaError { field, .. } => {
                let message = err.schema_message().unwrap();
                assert_eq!(field, "scalar_parameters[0].values");
                assert_eq!(
                    message,
                    r#""values" is only valid for kind "per_stage" or "seasonal", not "constant""#
                );
            }
            other => panic!("expected SchemaError, got: {other:?}"),
        }
    }

    #[test]
    fn payload_field_table_gives_every_field_an_owner() {
        let owned: BTreeSet<&str> = RawParameterKind::ALL
            .into_iter()
            .map(|kind| kind.payload_field().as_str())
            .collect();
        let fields: BTreeSet<&str> = PayloadField::ALL
            .into_iter()
            .map(PayloadField::as_str)
            .collect();
        assert_eq!(owned, fields);
    }

    #[cfg(feature = "schema")]
    #[test]
    fn payload_fields_are_every_payload_property_of_the_entry_schema() {
        let schema = serde_json::to_value(schemars::schema_for!(ScalarParameterJsonEntry)).unwrap();
        let properties: BTreeSet<&str> = schema["properties"]
            .as_object()
            .unwrap_or_else(|| panic!("entry schema has no properties: {schema}"))
            .keys()
            .map(String::as_str)
            .filter(|key| !matches!(*key, "id" | "name" | "kind"))
            .collect();
        let fields: BTreeSet<&str> = PayloadField::ALL
            .into_iter()
            .map(PayloadField::as_str)
            .collect();
        assert_eq!(properties, fields);
    }
}
