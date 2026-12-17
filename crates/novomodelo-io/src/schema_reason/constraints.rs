//! Reasons a generic-constraints file fails the schema check.

use std::fmt;

/// A schema failure of a generic-constraints file; `Display` is the English text.
#[derive(Debug, Clone, PartialEq)]
pub enum ConstraintsReason {
    /// The scalar-parameter ids leave no id for the data terms and selectors.
    NoRoomForDataIds,
    /// The scalar-parameter ids leave no id for the selectors.
    NoRoomForSelectors,
    /// A slack field that is set while the slack is disabled.
    SlackSetWhileDisabled {
        /// The slack key: `penalty` or `penalty_basis`.
        key: &'static str,
    },
    /// An enabled slack without a `penalty`.
    SlackPenaltyMissing,
    /// An enabled slack whose `penalty` is not above zero.
    SlackPenaltyNotPositive {
        /// The declared penalty.
        value: f64,
    },
    /// An enabled slack without a `penalty_basis`.
    SlackPenaltyBasisMissing,
    /// A named expression declared twice.
    DuplicateNamedExpression {
        /// The repeated name.
        name: String,
    },
    /// A named expression whose name is also a scalar parameter.
    NameSharedWithParameter {
        /// The shared name.
        name: String,
    },
    /// A bound-table value below zero, or at zero when zero is rejected.
    ValueBelowZero {
        /// Whether zero is accepted: the bound is `>= 0.0` when true, `> 0.0` when false.
        allow_zero: bool,
        /// The rejected value.
        value: f64,
    },
    /// A bound-table value that is negative or not finite.
    ValueNotFiniteNonNegative {
        /// The rejected value.
        value: f64,
    },
}

impl fmt::Display for ConstraintsReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoRoomForDataIds => f.write_str(
                "the scalar-parameter ids leave no room for the data terms and selectors of the \
                 constraints",
            ),
            Self::NoRoomForSelectors => f.write_str(
                "the scalar-parameter ids leave no room for the selectors of the constraints",
            ),
            Self::SlackSetWhileDisabled { key } => {
                write!(f, "slack.{key} is set but slack.enabled is false")
            }
            Self::SlackPenaltyMissing => {
                f.write_str("slack.enabled is true but slack.penalty is absent")
            }
            Self::SlackPenaltyNotPositive { value } => {
                write!(f, "slack.penalty must be > 0.0 when enabled, got {value}")
            }
            Self::SlackPenaltyBasisMissing => f.write_str(
                "slack.enabled is true but slack.penalty_basis is absent: use \"per_hour\" for \
                 a row in MW or m³/s, \"per_unit\" for a row in MWh or hm³",
            ),
            Self::DuplicateNamedExpression { name } => {
                write!(
                    f,
                    "duplicate named expression \"{name}\" in expressions array"
                )
            }
            Self::NameSharedWithParameter { name } => write!(
                f,
                "name \"{name}\" is declared as both a scalar parameter and a named \
                 expression; the \"@name\" namespace is shared"
            ),
            Self::ValueBelowZero { allow_zero, value } => {
                let bound = if *allow_zero { ">=" } else { ">" };
                write!(f, "value must be {bound} 0.0, got {value}")
            }
            Self::ValueNotFiniteNonNegative { value } => {
                write!(f, "value must be finite and >= 0.0, got {value}")
            }
        }
    }
}

#[cfg(any(test, feature = "test-support"))]
impl ConstraintsReason {
    /// One reason per variant, named by the variant.
    #[must_use]
    pub fn samples() -> Vec<(&'static str, Self)> {
        vec![
            ("NoRoomForDataIds", Self::NoRoomForDataIds),
            ("NoRoomForSelectors", Self::NoRoomForSelectors),
            (
                "SlackSetWhileDisabled",
                Self::SlackSetWhileDisabled {
                    key: "penalty_basis",
                },
            ),
            ("SlackPenaltyMissing", Self::SlackPenaltyMissing),
            (
                "SlackPenaltyNotPositive",
                Self::SlackPenaltyNotPositive { value: -3.5 },
            ),
            ("SlackPenaltyBasisMissing", Self::SlackPenaltyBasisMissing),
            (
                "DuplicateNamedExpression",
                Self::DuplicateNamedExpression {
                    name: "total_flow".to_owned(),
                },
            ),
            (
                "NameSharedWithParameter",
                Self::NameSharedWithParameter {
                    name: "total_flow".to_owned(),
                },
            ),
            (
                "ValueBelowZero",
                Self::ValueBelowZero {
                    allow_zero: true,
                    value: -2.5,
                },
            ),
            (
                "ValueNotFiniteNonNegative",
                Self::ValueNotFiniteNonNegative { value: -50.0 },
            ),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::ConstraintsReason;
    use super::ConstraintsReason::{
        DuplicateNamedExpression, NameSharedWithParameter, NoRoomForDataIds, NoRoomForSelectors,
        SlackPenaltyBasisMissing, SlackPenaltyMissing, SlackPenaltyNotPositive,
        SlackSetWhileDisabled, ValueBelowZero, ValueNotFiniteNonNegative,
    };

    #[test]
    fn display_matches_the_pre_migration_text() {
        let table: [(ConstraintsReason, &str); 9] = [
            (
                NoRoomForDataIds,
                "the scalar-parameter ids leave no room for the data terms and selectors of the \
                 constraints",
            ),
            (
                NoRoomForSelectors,
                "the scalar-parameter ids leave no room for the selectors of the constraints",
            ),
            (
                SlackSetWhileDisabled { key: "penalty" },
                "slack.penalty is set but slack.enabled is false",
            ),
            (
                SlackSetWhileDisabled {
                    key: "penalty_basis",
                },
                "slack.penalty_basis is set but slack.enabled is false",
            ),
            (
                SlackPenaltyMissing,
                "slack.enabled is true but slack.penalty is absent",
            ),
            (
                SlackPenaltyNotPositive { value: -3.5 },
                "slack.penalty must be > 0.0 when enabled, got -3.5",
            ),
            (
                SlackPenaltyBasisMissing,
                "slack.enabled is true but slack.penalty_basis is absent: use \"per_hour\" for \
                 a row in MW or m³/s, \"per_unit\" for a row in MWh or hm³",
            ),
            (
                DuplicateNamedExpression {
                    name: "total_flow".to_owned(),
                },
                "duplicate named expression \"total_flow\" in expressions array",
            ),
            (
                NameSharedWithParameter {
                    name: "total_flow".to_owned(),
                },
                "name \"total_flow\" is declared as both a scalar parameter and a named \
                 expression; the \"@name\" namespace is shared",
            ),
        ];
        for (reason, expected) in table {
            assert_eq!(reason.to_string(), expected);
        }
    }

    #[test]
    fn bounds_display_matches_the_pre_migration_text() {
        let table: [(ConstraintsReason, &str); 3] = [
            (
                ValueBelowZero {
                    allow_zero: true,
                    value: -2.5,
                },
                "value must be >= 0.0, got -2.5",
            ),
            (
                ValueBelowZero {
                    allow_zero: false,
                    value: 0.0,
                },
                "value must be > 0.0, got 0",
            ),
            (
                ValueNotFiniteNonNegative { value: -50.0 },
                "value must be finite and >= 0.0, got -50",
            ),
        ];
        for (reason, expected) in table {
            assert_eq!(reason.to_string(), expected);
        }
    }
}
