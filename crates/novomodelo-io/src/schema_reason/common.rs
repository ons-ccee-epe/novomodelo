//! Reasons shared by several file families.

use std::fmt;

use chrono::NaiveDate;

/// The kind of reference cycle a [`CommonReason::ReferenceCycle`] reports.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CycleKind {
    /// A cycle among named expressions.
    NamedExpression,
    /// A cycle among expression parameters.
    ExpressionParameter,
}

impl fmt::Display for CycleKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::NamedExpression => "named-expression",
            Self::ExpressionParameter => "expression-parameter",
        })
    }
}

/// A schema failure that more than one file family reports; `Display` is the English text.
#[derive(Debug, Clone, PartialEq)]
pub enum CommonReason {
    /// A date that is not an ISO-8601 calendar date (`YYYY-MM-DD`).
    InvalidIsoDate {
        /// The text as written in the file.
        raw: String,
    },
    /// An id that appears twice in one entity array.
    DuplicateId {
        /// The repeated id.
        id: i32,
        /// Name of the array that holds it.
        array: &'static str,
    },
    /// A field below zero where zero or more is required.
    MustBeNonNegative {
        /// JSON key or composed field path.
        name: String,
        /// The offending value.
        value: f64,
    },
    /// An upper bound below its lower bound.
    UpperBelowLower {
        /// Name of the upper bound.
        upper: &'static str,
        /// Value of the upper bound.
        upper_value: f64,
        /// Name of the lower bound.
        lower: &'static str,
        /// Value of the lower bound.
        lower_value: f64,
    },
    /// A field that must be finite and strictly positive.
    MustBeFinitePositive {
        /// JSON key.
        name: &'static str,
        /// The offending value.
        value: f64,
    },
    /// A value that is NaN or infinite.
    ValueNotFinite {
        /// The offending value.
        value: f64,
    },
    /// A dated window whose end is not after its start.
    WindowEndNotAfterStart {
        /// Label of the windowed array.
        surface: String,
        /// Index of the offending entry.
        index: usize,
        /// Label of the entity id column.
        entity_label: &'static str,
        /// Id of the entity the window belongs to.
        entity_id: i32,
        /// Start of the window.
        start_date: NaiveDate,
        /// End of the window.
        end_date: NaiveDate,
    },
    /// A windowed value that is NaN or infinite.
    WindowValueNotFinite {
        /// Label of the windowed array.
        surface: String,
        /// Index of the offending entry.
        index: usize,
        /// Name of the value field.
        value_label: &'static str,
        /// The offending value.
        value: f64,
    },
    /// Two windows of one entity that overlap.
    OverlappingWindows {
        /// Label of the windowed array.
        surface: String,
        /// Label of the entity id column.
        entity_label: &'static str,
        /// Id of the entity the windows belong to.
        entity_id: i32,
        /// Index of the earlier window.
        previous_index: usize,
        /// End of the earlier window.
        previous_end: NaiveDate,
        /// Index of the later window.
        current_index: usize,
        /// Start of the later window.
        current_start: NaiveDate,
    },
    /// A value that is negative, NaN or infinite where a non-negative finite one is required.
    ValueNotNonNegativeFinite {
        /// The offending value.
        value: f64,
    },
    /// A value that is null.
    ValueNull,
    /// A start date that appears twice under one key.
    DuplicateStartDate {
        /// The repeated start date.
        start_date: NaiveDate,
        /// Name of the array that holds it.
        key: &'static str,
    },
    /// A reference cycle among expressions.
    ReferenceCycle {
        /// Which kind of reference forms the cycle.
        kind: CycleKind,
        /// The cycle's nodes in order, ending on the node it started from.
        path: Vec<String>,
    },
}

impl fmt::Display for CommonReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidIsoDate { raw } => {
                write!(f, "'{raw}' is not a valid ISO-8601 date (YYYY-MM-DD)")
            }
            Self::DuplicateId { id, array } => write!(f, "duplicate id {id} in {array} array"),
            Self::MustBeNonNegative { name, value } => {
                write!(f, "{name} must be >= 0.0, got {value}")
            }
            Self::UpperBelowLower {
                upper,
                upper_value,
                lower,
                lower_value,
            } => write!(
                f,
                "{upper} ({upper_value}) must be >= {lower} ({lower_value})"
            ),
            Self::MustBeFinitePositive { name, value } => {
                write!(f, "{name} must be finite and > 0.0, got {value}")
            }
            Self::ValueNotFinite { value } => write!(f, "value must be finite, got {value}"),
            Self::WindowEndNotAfterStart {
                surface,
                index,
                entity_label,
                entity_id,
                start_date,
                end_date,
            } => write!(
                f,
                "{surface}[{index}]: end_date must be after start_date for {entity_label} \
                 {entity_id} (start_date={start_date}, end_date={end_date})"
            ),
            Self::WindowValueNotFinite {
                surface,
                index,
                value_label,
                value,
            } => write!(
                f,
                "{surface}[{index}].{value_label} must be a finite number, got {value}"
            ),
            Self::OverlappingWindows {
                surface,
                entity_label,
                entity_id,
                previous_index,
                previous_end,
                current_index,
                current_start,
            } => write!(
                f,
                "{surface}: overlapping windows for {entity_label} {entity_id}: entry \
                 [{previous_index}] ends on {previous_end} but entry [{current_index}] starts \
                 on {current_start}"
            ),
            Self::ValueNotNonNegativeFinite { value } => {
                write!(f, "value must be non-negative and finite, got {value}")
            }
            Self::ValueNull => f.write_str("value must not be null"),
            Self::DuplicateStartDate { start_date, key } => {
                write!(f, "duplicate start_date {start_date} in {key}")
            }
            Self::ReferenceCycle { kind, path } => {
                write!(f, "{kind} reference cycle detected: {}", path.join(" -> "))
            }
        }
    }
}

#[cfg(any(test, feature = "test-support"))]
impl CommonReason {
    /// One reason per variant, named by the variant.
    #[must_use]
    pub fn samples() -> Vec<(&'static str, Self)> {
        use crate::test_support::date;

        vec![
            (
                "InvalidIsoDate",
                Self::InvalidIsoDate {
                    raw: "2024-13-01".to_owned(),
                },
            ),
            (
                "DuplicateId",
                Self::DuplicateId {
                    id: 7,
                    array: "thermals",
                },
            ),
            (
                "MustBeNonNegative",
                Self::MustBeNonNegative {
                    name: "limits.min_mw".to_owned(),
                    value: -2.5,
                },
            ),
            (
                "UpperBelowLower",
                Self::UpperBelowLower {
                    upper: "max_mw",
                    upper_value: 5.0,
                    lower: "min_mw",
                    lower_value: 10.0,
                },
            ),
            (
                "MustBeFinitePositive",
                Self::MustBeFinitePositive {
                    name: "lead_time_hours",
                    value: 0.0,
                },
            ),
            ("ValueNotFinite", Self::ValueNotFinite { value: f64::NAN }),
            (
                "WindowEndNotAfterStart",
                Self::WindowEndNotAfterStart {
                    surface: "post_study_stages".to_owned(),
                    index: 2,
                    entity_label: "thermal_id",
                    entity_id: 4,
                    start_date: date(2024, 2, 1),
                    end_date: date(2024, 1, 1),
                },
            ),
            (
                "WindowValueNotFinite",
                Self::WindowValueNotFinite {
                    surface: "post_study_stages".to_owned(),
                    index: 1,
                    value_label: "min_mw",
                    value: f64::INFINITY,
                },
            ),
            (
                "OverlappingWindows",
                Self::OverlappingWindows {
                    surface: "post_study_stages".to_owned(),
                    entity_label: "thermal_id",
                    entity_id: 4,
                    previous_index: 0,
                    previous_end: date(2024, 3, 1),
                    current_index: 1,
                    current_start: date(2024, 2, 1),
                },
            ),
            (
                "ValueNotNonNegativeFinite",
                Self::ValueNotNonNegativeFinite { value: -1.0 },
            ),
            ("ValueNull", Self::ValueNull),
            (
                "DuplicateStartDate",
                Self::DuplicateStartDate {
                    start_date: date(2024, 1, 1),
                    key: "stages",
                },
            ),
            (
                "ReferenceCycle",
                Self::ReferenceCycle {
                    kind: CycleKind::NamedExpression,
                    path: ["a", "b", "a"].map(str::to_owned).to_vec(),
                },
            ),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::CommonReason::{
        DuplicateId, DuplicateStartDate, InvalidIsoDate, MustBeFinitePositive, MustBeNonNegative,
        OverlappingWindows, ReferenceCycle, UpperBelowLower, ValueNotFinite,
        ValueNotNonNegativeFinite, ValueNull, WindowEndNotAfterStart, WindowValueNotFinite,
    };
    use super::{CommonReason, CycleKind};
    use crate::test_support::date;

    #[test]
    fn display_matches_the_pre_migration_text() {
        let table: [(CommonReason, &str); 13] = [
            (
                InvalidIsoDate {
                    raw: "2024-13-01".to_owned(),
                },
                "'2024-13-01' is not a valid ISO-8601 date (YYYY-MM-DD)",
            ),
            (
                DuplicateId {
                    id: 7,
                    array: "thermals",
                },
                "duplicate id 7 in thermals array",
            ),
            (
                MustBeNonNegative {
                    name: "limits.min_mw".to_owned(),
                    value: -2.5,
                },
                "limits.min_mw must be >= 0.0, got -2.5",
            ),
            (
                UpperBelowLower {
                    upper: "max_mw",
                    upper_value: 5.0,
                    lower: "min_mw",
                    lower_value: 10.0,
                },
                "max_mw (5) must be >= min_mw (10)",
            ),
            (
                MustBeFinitePositive {
                    name: "lead_time_hours",
                    value: 0.0,
                },
                "lead_time_hours must be finite and > 0.0, got 0",
            ),
            (
                ValueNotFinite { value: f64::NAN },
                "value must be finite, got NaN",
            ),
            (
                WindowEndNotAfterStart {
                    surface: "post_study_stages".to_owned(),
                    index: 2,
                    entity_label: "thermal_id",
                    entity_id: 4,
                    start_date: date(2024, 2, 1),
                    end_date: date(2024, 1, 1),
                },
                "post_study_stages[2]: end_date must be after start_date for thermal_id 4 \
                 (start_date=2024-02-01, end_date=2024-01-01)",
            ),
            (
                WindowValueNotFinite {
                    surface: "post_study_stages".to_owned(),
                    index: 1,
                    value_label: "min_mw",
                    value: f64::INFINITY,
                },
                "post_study_stages[1].min_mw must be a finite number, got inf",
            ),
            (
                OverlappingWindows {
                    surface: "post_study_stages".to_owned(),
                    entity_label: "thermal_id",
                    entity_id: 4,
                    previous_index: 0,
                    previous_end: date(2024, 3, 1),
                    current_index: 1,
                    current_start: date(2024, 2, 1),
                },
                "post_study_stages: overlapping windows for thermal_id 4: entry [0] ends on \
                 2024-03-01 but entry [1] starts on 2024-02-01",
            ),
            (
                ValueNotNonNegativeFinite { value: -1.0 },
                "value must be non-negative and finite, got -1",
            ),
            (ValueNull, "value must not be null"),
            (
                DuplicateStartDate {
                    start_date: date(2024, 1, 1),
                    key: "stages",
                },
                "duplicate start_date 2024-01-01 in stages",
            ),
            (
                ReferenceCycle {
                    kind: CycleKind::NamedExpression,
                    path: ["a", "b", "a"].map(str::to_owned).to_vec(),
                },
                "named-expression reference cycle detected: a -> b -> a",
            ),
        ];
        assert_eq!(table.len(), CommonReason::samples().len());
        for (reason, expected) in table {
            assert_eq!(reason.to_string(), expected);
        }
    }

    #[test]
    fn cycle_kind_display_is_the_hyphenated_noun() {
        assert_eq!(CycleKind::NamedExpression.to_string(), "named-expression");
        assert_eq!(
            CycleKind::ExpressionParameter.to_string(),
            "expression-parameter"
        );
    }
}
