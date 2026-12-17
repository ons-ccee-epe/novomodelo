//! Reasons a per-phase solver profile is refused.

use std::fmt;

/// A per-phase solver-profile failure; `Display` is the English text.
#[derive(Debug, Clone, PartialEq)]
pub enum SolverProfileReason {
    /// A `primal_feasibility_tolerance` that is not finite.
    PrimalFeasibilityToleranceNotFinite {
        /// The configured tolerance.
        tolerance: f64,
        /// The phase's config key.
        phase_key: String,
    },
    /// A `dual_feasibility_tolerance` that is not finite or below the accepted minimum.
    DualFeasibilityToleranceOutOfRange {
        /// The configured tolerance.
        tolerance: f64,
        /// The phase's config key.
        phase_key: String,
        /// The smallest accepted tolerance.
        minimum: f64,
    },
    /// A `simplex_update_limit` above the accepted maximum.
    SimplexUpdateLimitTooLarge {
        /// The configured limit.
        limit: u32,
        /// The phase's config key.
        phase_key: String,
        /// The largest accepted limit.
        maximum: u32,
    },
    /// A `cost_perturbation` that is negative or not finite.
    CostPerturbationOutOfRange {
        /// The configured perturbation.
        value: f64,
        /// The phase's config key.
        phase_key: String,
    },
    /// A `factor_pivot_threshold` outside the accepted range.
    FactorPivotThresholdOutOfRange {
        /// The configured threshold.
        value: f64,
        /// The phase's config key.
        phase_key: String,
        /// The smallest accepted threshold.
        minimum: f64,
        /// The largest accepted threshold.
        maximum: f64,
    },
    /// A `steepest_edge_devex_fallback_threshold` below one or not finite.
    DevexFallbackThresholdOutOfRange {
        /// The configured threshold.
        value: f64,
        /// The phase's config key.
        phase_key: String,
    },
    /// A per-phase override the CLP backend rejects.
    ClpOverrideUnsupported {
        /// The first override the phase sets.
        field: &'static str,
        /// The override's value, when the message reports it.
        value: Option<f64>,
        /// The phase's config key.
        phase_key: String,
    },
}

impl fmt::Display for SolverProfileReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PrimalFeasibilityToleranceNotFinite {
                tolerance,
                phase_key,
            } => write!(
                f,
                "unsupported primal_feasibility_tolerance {tolerance} for backend \"highs\" in \
                 phase \"{phase_key}\": value must be finite"
            ),
            Self::DualFeasibilityToleranceOutOfRange {
                tolerance,
                phase_key,
                minimum,
            } => write!(
                f,
                "unsupported dual_feasibility_tolerance {tolerance} for backend \"highs\" in \
                 phase \"{phase_key}\": value must be finite and >= {minimum}"
            ),
            Self::SimplexUpdateLimitTooLarge {
                limit,
                phase_key,
                maximum,
            } => write!(
                f,
                "unsupported simplex_update_limit {limit} for backend \"highs\" in phase \
                 \"{phase_key}\": value must be <= {maximum}"
            ),
            Self::CostPerturbationOutOfRange { value, phase_key } => write!(
                f,
                "unsupported cost_perturbation {value} for backend \"highs\" in phase \
                 \"{phase_key}\": value must be finite and >= 0"
            ),
            Self::FactorPivotThresholdOutOfRange {
                value,
                phase_key,
                minimum,
                maximum,
            } => write!(
                f,
                "unsupported factor_pivot_threshold {value} for backend \"highs\" in phase \
                 \"{phase_key}\": value must be in [{minimum}, {maximum}]"
            ),
            Self::DevexFallbackThresholdOutOfRange { value, phase_key } => write!(
                f,
                "unsupported steepest_edge_devex_fallback_threshold {value} for backend \
                 \"highs\" in phase \"{phase_key}\": value must be finite and >= 1.0"
            ),
            Self::ClpOverrideUnsupported {
                field,
                value,
                phase_key,
            } => {
                write!(f, "solver profile field \"{field}\"")?;
                if let Some(value) = value {
                    write!(f, " ({value})")?;
                }
                write!(
                    f,
                    " for phase \"{phase_key}\" is unsupported on backend \"clp\": rejected \
                     until CLP is re-measured"
                )
            }
        }
    }
}

#[cfg(any(test, feature = "test-support"))]
impl SolverProfileReason {
    /// One reason per variant, named by the variant.
    #[must_use]
    pub fn samples() -> Vec<(&'static str, Self)> {
        vec![
            (
                "PrimalFeasibilityToleranceNotFinite",
                Self::PrimalFeasibilityToleranceNotFinite {
                    tolerance: f64::NAN,
                    phase_key: "forward".to_owned(),
                },
            ),
            (
                "DualFeasibilityToleranceOutOfRange",
                Self::DualFeasibilityToleranceOutOfRange {
                    tolerance: 1e-12,
                    phase_key: "backward".to_owned(),
                    minimum: 1e-10,
                },
            ),
            (
                "SimplexUpdateLimitTooLarge",
                Self::SimplexUpdateLimitTooLarge {
                    limit: 2_147_483_648,
                    phase_key: "forward".to_owned(),
                    maximum: 2_147_483_647,
                },
            ),
            (
                "CostPerturbationOutOfRange",
                Self::CostPerturbationOutOfRange {
                    value: -1.0,
                    phase_key: "simulation".to_owned(),
                },
            ),
            (
                "FactorPivotThresholdOutOfRange",
                Self::FactorPivotThresholdOutOfRange {
                    value: 0.75,
                    phase_key: "forward".to_owned(),
                    minimum: 8e-4,
                    maximum: 0.5,
                },
            ),
            (
                "DevexFallbackThresholdOutOfRange",
                Self::DevexFallbackThresholdOutOfRange {
                    value: 0.5,
                    phase_key: "backward".to_owned(),
                },
            ),
            (
                "ClpOverrideUnsupported::WithValue",
                Self::ClpOverrideUnsupported {
                    field: "primal_feasibility_tolerance",
                    value: Some(1e-6),
                    phase_key: "forward".to_owned(),
                },
            ),
            (
                "ClpOverrideUnsupported::WithoutValue",
                Self::ClpOverrideUnsupported {
                    field: "scale",
                    value: None,
                    phase_key: "simulation".to_owned(),
                },
            ),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::SolverProfileReason;

    #[test]
    fn display_matches_the_pre_migration_text() {
        let expected: [(&str, &str); 8] = [
            (
                "PrimalFeasibilityToleranceNotFinite",
                "unsupported primal_feasibility_tolerance NaN for backend \"highs\" in phase \
                 \"forward\": value must be finite",
            ),
            (
                "DualFeasibilityToleranceOutOfRange",
                "unsupported dual_feasibility_tolerance 0.000000000001 for backend \"highs\" in \
                 phase \"backward\": value must be finite and >= 0.0000000001",
            ),
            (
                "SimplexUpdateLimitTooLarge",
                "unsupported simplex_update_limit 2147483648 for backend \"highs\" in phase \
                 \"forward\": value must be <= 2147483647",
            ),
            (
                "CostPerturbationOutOfRange",
                "unsupported cost_perturbation -1 for backend \"highs\" in phase \
                 \"simulation\": value must be finite and >= 0",
            ),
            (
                "FactorPivotThresholdOutOfRange",
                "unsupported factor_pivot_threshold 0.75 for backend \"highs\" in phase \
                 \"forward\": value must be in [0.0008, 0.5]",
            ),
            (
                "DevexFallbackThresholdOutOfRange",
                "unsupported steepest_edge_devex_fallback_threshold 0.5 for backend \"highs\" in \
                 phase \"backward\": value must be finite and >= 1.0",
            ),
            (
                "ClpOverrideUnsupported::WithValue",
                "solver profile field \"primal_feasibility_tolerance\" (0.000001) for phase \
                 \"forward\" is unsupported on backend \"clp\": rejected until CLP is \
                 re-measured",
            ),
            (
                "ClpOverrideUnsupported::WithoutValue",
                "solver profile field \"scale\" for phase \"simulation\" is unsupported on \
                 backend \"clp\": rejected until CLP is re-measured",
            ),
        ];
        let samples = SolverProfileReason::samples();
        assert_eq!(expected.len(), samples.len());
        for ((name, reason), (expected_name, text)) in samples.iter().zip(expected) {
            assert_eq!(*name, expected_name);
            assert_eq!(reason.to_string(), text, "{name}");
        }
    }
}
