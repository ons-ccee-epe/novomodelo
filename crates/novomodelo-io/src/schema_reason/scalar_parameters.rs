//! Reasons a scalar-parameters file fails the schema check.

use std::fmt;

/// A schema failure of a scalar-parameters file; `Display` is the English text.
#[derive(Debug, Clone, PartialEq)]
pub enum ScalarParametersReason {
    /// An `id` declared by two parameters.
    DuplicateParameterId {
        /// The repeated id.
        id: i32,
    },
    /// A parameter whose `name` is empty.
    EmptyName,
    /// A `name` with leading or trailing whitespace.
    NameHasOuterWhitespace {
        /// The name as written.
        name: String,
    },
    /// A `name` declared by two parameters.
    DuplicateName {
        /// The repeated name.
        name: String,
    },
    /// A payload field that belongs to other kinds.
    PayloadFieldForOtherKind {
        /// The payload field present.
        field: &'static str,
        /// The kinds that own the field.
        owners: Vec<&'static str>,
        /// The kind the parameter declares.
        kind: &'static str,
    },
    /// A kind without the payload field it reads.
    KindRequiresField {
        /// The declared kind.
        kind: &'static str,
        /// The missing payload field.
        field: &'static str,
    },
    /// A kind whose payload list is empty.
    KindRequiresEntry {
        /// The declared kind.
        kind: &'static str,
    },
    /// A `stage_id` repeated in `per_stage` values.
    DuplicateStageValue {
        /// The repeated stage id.
        stage_id: i32,
    },
    /// `per_stage` stage ids that do not run 0, 1, 2, and so on.
    StageValuesNotContiguous {
        /// The stage id the sequence called for.
        expected: i32,
        /// The stage id found.
        actual: i32,
    },
    /// A `per_stage` value that is NaN or infinite.
    StageValueNotFinite {
        /// The stage id of the value.
        stage_id: i32,
        /// The offending value.
        value: f64,
    },
    /// A `season_id` repeated in `seasonal` values.
    DuplicateSeasonValue {
        /// The repeated season id.
        season_id: i32,
    },
    /// A `seasonal` value that is NaN or infinite.
    SeasonValueNotFinite {
        /// The season id of the value.
        season_id: i32,
        /// The offending value.
        value: f64,
    },
    /// A `(stage_id, block_id)` pair repeated in `per_stage_block` values.
    DuplicateStageBlockValue {
        /// The stage id of the pair.
        stage_id: i32,
        /// The block id of the pair.
        block_id: i32,
    },
    /// A `per_stage_block` value that is NaN or infinite.
    StageBlockValueNotFinite {
        /// The stage id of the value.
        stage_id: i32,
        /// The block id of the value.
        block_id: i32,
        /// The offending value.
        value: f64,
    },
}

impl fmt::Display for ScalarParametersReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DuplicateParameterId { id } => write!(f, "duplicate id {id}"),
            Self::EmptyName => f.write_str("name must not be empty"),
            Self::NameHasOuterWhitespace { name } => write!(
                f,
                "name must not have leading or trailing whitespace, got {name:?}"
            ),
            Self::DuplicateName { name } => write!(f, "duplicate name {name:?}"),
            Self::PayloadFieldForOtherKind {
                field,
                owners,
                kind,
            } => {
                write!(f, "\"{field}\" is only valid for kind ")?;
                for (i, owner) in owners.iter().enumerate() {
                    if i > 0 {
                        f.write_str(" or ")?;
                    }
                    write!(f, "\"{owner}\"")?;
                }
                write!(f, ", not \"{kind}\"")
            }
            Self::KindRequiresField { kind, field } => {
                let article = if *field == "expression" { "an" } else { "a" };
                write!(f, "\"{kind}\" kind requires {article} \"{field}\" field")
            }
            Self::KindRequiresEntry { kind } => {
                write!(f, "\"{kind}\" kind requires at least one entry")
            }
            Self::DuplicateStageValue { stage_id } => {
                write!(f, "duplicate stage_id {stage_id} in per_stage values")
            }
            Self::StageValuesNotContiguous { expected, actual } => write!(
                f,
                "per_stage values must have contiguous stage_ids starting at 0; expected \
                 stage_id {expected} but got {actual}"
            ),
            Self::StageValueNotFinite { stage_id, value } => {
                write!(
                    f,
                    "value for stage_id {stage_id} must be finite, got {value}"
                )
            }
            Self::DuplicateSeasonValue { season_id } => {
                write!(f, "duplicate season_id {season_id} in seasonal values")
            }
            Self::SeasonValueNotFinite { season_id, value } => write!(
                f,
                "value for season_id {season_id} must be finite, got {value}"
            ),
            Self::DuplicateStageBlockValue { stage_id, block_id } => write!(
                f,
                "duplicate (stage_id, block_id) pair ({stage_id}, {block_id}) in per_stage_block \
                 values"
            ),
            Self::StageBlockValueNotFinite {
                stage_id,
                block_id,
                value,
            } => write!(
                f,
                "value for (stage_id {stage_id}, block_id {block_id}) must be finite, got {value}"
            ),
        }
    }
}

#[cfg(any(test, feature = "test-support"))]
impl ScalarParametersReason {
    /// One reason per variant, named by the variant.
    #[must_use]
    pub fn samples() -> Vec<(&'static str, Self)> {
        vec![
            ("DuplicateParameterId", Self::DuplicateParameterId { id: 7 }),
            ("EmptyName", Self::EmptyName),
            (
                "NameHasOuterWhitespace",
                Self::NameHasOuterWhitespace {
                    name: " rho ".to_owned(),
                },
            ),
            (
                "DuplicateName",
                Self::DuplicateName {
                    name: "rho_eq_h1".to_owned(),
                },
            ),
            (
                "PayloadFieldForOtherKind",
                Self::PayloadFieldForOtherKind {
                    field: "values",
                    owners: vec!["per_stage", "seasonal"],
                    kind: "constant",
                },
            ),
            (
                "KindRequiresField",
                Self::KindRequiresField {
                    kind: "expression",
                    field: "expression",
                },
            ),
            (
                "KindRequiresEntry",
                Self::KindRequiresEntry { kind: "per_stage" },
            ),
            (
                "DuplicateStageValue",
                Self::DuplicateStageValue { stage_id: 3 },
            ),
            (
                "StageValuesNotContiguous",
                Self::StageValuesNotContiguous {
                    expected: 1,
                    actual: 2,
                },
            ),
            (
                "StageValueNotFinite",
                Self::StageValueNotFinite {
                    stage_id: 4,
                    value: f64::NAN,
                },
            ),
            (
                "DuplicateSeasonValue",
                Self::DuplicateSeasonValue { season_id: 5 },
            ),
            (
                "SeasonValueNotFinite",
                Self::SeasonValueNotFinite {
                    season_id: 6,
                    value: f64::INFINITY,
                },
            ),
            (
                "DuplicateStageBlockValue",
                Self::DuplicateStageBlockValue {
                    stage_id: 0,
                    block_id: 2,
                },
            ),
            (
                "StageBlockValueNotFinite",
                Self::StageBlockValueNotFinite {
                    stage_id: 1,
                    block_id: 0,
                    value: f64::NEG_INFINITY,
                },
            ),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::ScalarParametersReason;
    use super::ScalarParametersReason::{
        DuplicateName, DuplicateParameterId, DuplicateSeasonValue, DuplicateStageBlockValue,
        DuplicateStageValue, EmptyName, KindRequiresEntry, KindRequiresField,
        NameHasOuterWhitespace, PayloadFieldForOtherKind, SeasonValueNotFinite,
        StageBlockValueNotFinite, StageValueNotFinite, StageValuesNotContiguous,
    };

    #[test]
    fn display_matches_the_pre_migration_text() {
        let table: [(ScalarParametersReason, &str); 19] = [
            (DuplicateParameterId { id: 7 }, "duplicate id 7"),
            (EmptyName, "name must not be empty"),
            (
                NameHasOuterWhitespace {
                    name: " rho ".to_owned(),
                },
                "name must not have leading or trailing whitespace, got \" rho \"",
            ),
            (
                DuplicateName {
                    name: "rho_eq_h1".to_owned(),
                },
                "duplicate name \"rho_eq_h1\"",
            ),
            (
                PayloadFieldForOtherKind {
                    field: "values",
                    owners: vec!["per_stage", "seasonal"],
                    kind: "constant",
                },
                "\"values\" is only valid for kind \"per_stage\" or \"seasonal\", not \"constant\"",
            ),
            (
                PayloadFieldForOtherKind {
                    field: "block_values",
                    owners: vec!["per_stage_block"],
                    kind: "constant",
                },
                "\"block_values\" is only valid for kind \"per_stage_block\", not \"constant\"",
            ),
            (
                KindRequiresField {
                    kind: "expression",
                    field: "expression",
                },
                "\"expression\" kind requires an \"expression\" field",
            ),
            (
                KindRequiresField {
                    kind: "constant",
                    field: "value",
                },
                "\"constant\" kind requires a \"value\" field",
            ),
            (
                KindRequiresField {
                    kind: "per_stage",
                    field: "values",
                },
                "\"per_stage\" kind requires a \"values\" field",
            ),
            (
                KindRequiresField {
                    kind: "computed",
                    field: "computed_spec",
                },
                "\"computed\" kind requires a \"computed_spec\" field",
            ),
            (
                KindRequiresField {
                    kind: "per_stage_block",
                    field: "block_values",
                },
                "\"per_stage_block\" kind requires a \"block_values\" field",
            ),
            (
                KindRequiresEntry { kind: "seasonal" },
                "\"seasonal\" kind requires at least one entry",
            ),
            (
                DuplicateStageValue { stage_id: 3 },
                "duplicate stage_id 3 in per_stage values",
            ),
            (
                StageValuesNotContiguous {
                    expected: 1,
                    actual: 2,
                },
                "per_stage values must have contiguous stage_ids starting at 0; expected \
                 stage_id 1 but got 2",
            ),
            (
                StageValueNotFinite {
                    stage_id: 4,
                    value: f64::NAN,
                },
                "value for stage_id 4 must be finite, got NaN",
            ),
            (
                DuplicateSeasonValue { season_id: 5 },
                "duplicate season_id 5 in seasonal values",
            ),
            (
                SeasonValueNotFinite {
                    season_id: 6,
                    value: f64::INFINITY,
                },
                "value for season_id 6 must be finite, got inf",
            ),
            (
                DuplicateStageBlockValue {
                    stage_id: 0,
                    block_id: 2,
                },
                "duplicate (stage_id, block_id) pair (0, 2) in per_stage_block values",
            ),
            (
                StageBlockValueNotFinite {
                    stage_id: 1,
                    block_id: 0,
                    value: f64::NEG_INFINITY,
                },
                "value for (stage_id 1, block_id 0) must be finite, got -inf",
            ),
        ];
        for (reason, expected) in table {
            assert_eq!(reason.to_string(), expected);
        }
    }
}
