//! Reasons `penalties.json` and a `buses.json` deficit curve fail the schema check.

use std::fmt;

use crate::deficit_curve::DeficitCurveDefect;

/// A schema failure of the penalty or bus files; `Display` is the English text.
#[derive(Debug, Clone, PartialEq)]
pub enum PenaltiesReason {
    /// A penalty that must be strictly positive.
    PenaltyNotPositive {
        /// The declared value.
        value: f64,
    },
    /// A penalty that must be at least zero.
    PenaltyNegative {
        /// The declared value.
        value: f64,
    },
    /// A deficit-segment curve that breaks one of its rules.
    DeficitCurve {
        /// The broken rule.
        defect: DeficitCurveDefect,
    },
}

impl fmt::Display for PenaltiesReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PenaltyNotPositive { value } => {
                write!(f, "penalty value must be > 0.0, got {value}")
            }
            Self::PenaltyNegative { value } => {
                write!(f, "penalty value must be >= 0.0, got {value}")
            }
            Self::DeficitCurve { defect } => fmt::Display::fmt(defect, f),
        }
    }
}

#[cfg(any(test, feature = "test-support"))]
impl PenaltiesReason {
    /// One reason per variant, named by the variant.
    #[must_use]
    pub fn samples() -> Vec<(&'static str, Self)> {
        vec![
            (
                "PenaltyNotPositive",
                Self::PenaltyNotPositive { value: 0.0 },
            ),
            ("PenaltyNegative", Self::PenaltyNegative { value: -1.5 }),
            (
                "DeficitCurve",
                Self::DeficitCurve {
                    defect: DeficitCurveDefect::DepthNegative { depth: -5.0 },
                },
            ),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::PenaltiesReason;
    use super::PenaltiesReason::{DeficitCurve, PenaltyNegative, PenaltyNotPositive};
    use crate::deficit_curve::DeficitCurveDefect;

    #[test]
    fn display_matches_the_pre_migration_text() {
        let table: [(PenaltiesReason, &str); 3] = [
            (
                PenaltyNotPositive { value: 0.0 },
                "penalty value must be > 0.0, got 0",
            ),
            (
                PenaltyNegative { value: -1.5 },
                "penalty value must be >= 0.0, got -1.5",
            ),
            (
                DeficitCurve {
                    defect: DeficitCurveDefect::DepthNegative { depth: -5.0 },
                },
                "depth_mw must be >= 0.0, got -5",
            ),
        ];
        assert_eq!(table.len(), PenaltiesReason::samples().len());
        for (reason, expected) in table {
            assert_eq!(reason.to_string(), expected);
        }
    }
}
