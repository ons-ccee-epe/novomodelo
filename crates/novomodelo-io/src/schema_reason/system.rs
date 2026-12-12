//! Reasons a `system/` entity file fails the schema check.

use std::fmt;

/// A schema failure of a `system/` entity file; `Display` is the English text.
#[derive(Debug, Clone, PartialEq)]
pub enum SystemReason {
    /// A thermal plant whose `anticipated_config.lead_stages` is zero.
    LeadStagesZero,
    /// A field that must be finite and at least zero.
    MustBeFiniteNonNegative {
        /// JSON key.
        name: &'static str,
        /// The declared value.
        value: f64,
    },
}

impl fmt::Display for SystemReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LeadStagesZero => f.write_str("lead_stages must be >= 1, got 0"),
            Self::MustBeFiniteNonNegative { name, value } => {
                write!(f, "{name} must be finite and >= 0.0, got {value}")
            }
        }
    }
}

#[cfg(any(test, feature = "test-support"))]
impl SystemReason {
    /// One reason per variant, named by the variant.
    #[must_use]
    pub fn samples() -> Vec<(&'static str, Self)> {
        vec![
            ("LeadStagesZero", Self::LeadStagesZero),
            (
                "MustBeFiniteNonNegative",
                Self::MustBeFiniteNonNegative {
                    name: "curtailment_cost",
                    value: f64::NAN,
                },
            ),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::SystemReason;
    use super::SystemReason::{LeadStagesZero, MustBeFiniteNonNegative};

    #[test]
    fn thermal_pumping_ncs_display_matches_the_pre_migration_text() {
        let table: [(SystemReason, &str); 2] = [
            (LeadStagesZero, "lead_stages must be >= 1, got 0"),
            (
                MustBeFiniteNonNegative {
                    name: "curtailment_cost",
                    value: f64::NAN,
                },
                "curtailment_cost must be finite and >= 0.0, got NaN",
            ),
        ];
        assert_eq!(table.len(), SystemReason::samples().len());
        for (reason, expected) in table {
            assert_eq!(reason.to_string(), expected);
        }

        assert_eq!(
            MustBeFiniteNonNegative {
                name: "curtailment_cost",
                value: -0.25,
            }
            .to_string(),
            "curtailment_cost must be finite and >= 0.0, got -0.25"
        );
    }
}
