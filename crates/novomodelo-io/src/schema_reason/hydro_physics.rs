//! Reasons the tailrace, reservoir-geometry and evaporation files fail the schema check.

use std::fmt;

/// A schema failure of the hydro physics tables; `Display` is the English text.
#[derive(Debug, Clone, PartialEq)]
pub enum HydroPhysicsReason {
    /// A tailrace segment whose `outflow_max_m3s` is below its `outflow_min_m3s`.
    TailraceOutflowBoundsInverted {
        /// The declared `outflow_max_m3s`.
        max: f64,
        /// The declared `outflow_min_m3s`.
        min: f64,
    },
    /// A tailrace polynomial coefficient that is `NaN` or infinite.
    CoefficientNotFinite {
        /// The declared coefficient.
        value: f64,
    },
}

impl fmt::Display for HydroPhysicsReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TailraceOutflowBoundsInverted { max, min } => write!(
                f,
                "upper bound must be >= lower bound, got outflow_max_m3s={max} < \
                 outflow_min_m3s={min}"
            ),
            Self::CoefficientNotFinite { value } => {
                write!(f, "coefficient must be finite, got {value}")
            }
        }
    }
}

#[cfg(any(test, feature = "test-support"))]
impl HydroPhysicsReason {
    /// One reason per variant, named by the variant.
    #[must_use]
    pub fn samples() -> Vec<(&'static str, Self)> {
        vec![
            (
                "TailraceOutflowBoundsInverted",
                Self::TailraceOutflowBoundsInverted {
                    max: 500.0,
                    min: 1000.0,
                },
            ),
            (
                "CoefficientNotFinite",
                Self::CoefficientNotFinite { value: f64::NAN },
            ),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::HydroPhysicsReason;
    use super::HydroPhysicsReason::{CoefficientNotFinite, TailraceOutflowBoundsInverted};

    #[test]
    fn display_matches_the_pre_migration_text() {
        let table: [(HydroPhysicsReason, &str); 2] = [
            (
                TailraceOutflowBoundsInverted {
                    max: 500.0,
                    min: 1000.0,
                },
                "upper bound must be >= lower bound, got outflow_max_m3s=500 < \
                 outflow_min_m3s=1000",
            ),
            (
                CoefficientNotFinite { value: f64::NAN },
                "coefficient must be finite, got NaN",
            ),
        ];
        assert_eq!(table.len(), HydroPhysicsReason::samples().len());
        for (reason, expected) in table {
            assert_eq!(reason.to_string(), expected);
        }

        assert_eq!(
            CoefficientNotFinite {
                value: f64::NEG_INFINITY,
            }
            .to_string(),
            "coefficient must be finite, got -inf"
        );
    }
}
