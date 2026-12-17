//! Reasons the loop parameters refuse a stopping rule or the cost scale factor.

use std::fmt;

use crate::cut_selection::CutSelectionConfigError;

/// A loop-parameter failure; `Display` is the English text.
#[derive(Debug, Clone, PartialEq)]
pub enum ParamsReason {
    /// A `bound_stalling` stopping rule with a zero-iteration window.
    BoundStallingIterationsZero {
        /// The window size the rule was configured with.
        iterations: u32,
    },
    /// A `bound_stalling` stopping rule whose tolerance is negative or not finite.
    BoundStallingToleranceInvalid {
        /// The tolerance the rule was configured with.
        tolerance: f64,
    },
    /// A `gap` stopping rule that sets neither tolerance.
    GapToleranceMissing,
    /// A `modeling.cost_scale_factor` that is not finite and positive.
    CostScaleFactorInvalid {
        /// The factor the configuration resolved to.
        cost_scale_factor: f64,
    },
    /// A `cut_selection` configuration the parser refuses.
    CutSelection(CutSelectionConfigError),
}

impl fmt::Display for ParamsReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BoundStallingIterationsZero { iterations } => write!(
                f,
                "bound_stalling stopping rule requires iterations >= 1, got {iterations}"
            ),
            Self::BoundStallingToleranceInvalid { tolerance } => write!(
                f,
                "bound_stalling stopping rule requires tolerance to be finite and >= 0, \
                 got {tolerance}"
            ),
            Self::GapToleranceMissing => f.write_str(
                "gap stopping rule requires at least one of tolerance / relative_tolerance \
                 to be present",
            ),
            Self::CostScaleFactorInvalid { cost_scale_factor } => write!(
                f,
                "modeling.cost_scale_factor ({cost_scale_factor}) must be finite and > 0"
            ),
            Self::CutSelection(source) => write!(f, "cut_selection config error: {source}"),
        }
    }
}

#[cfg(any(test, feature = "test-support"))]
impl ParamsReason {
    /// One reason per variant, named by the variant.
    #[must_use]
    pub fn samples() -> Vec<(&'static str, Self)> {
        vec![
            (
                "BoundStallingIterationsZero",
                Self::BoundStallingIterationsZero { iterations: 0 },
            ),
            (
                "BoundStallingToleranceInvalid",
                Self::BoundStallingToleranceInvalid { tolerance: -0.5 },
            ),
            ("GapToleranceMissing", Self::GapToleranceMissing),
            (
                "CostScaleFactorInvalid",
                Self::CostScaleFactorInvalid {
                    cost_scale_factor: 0.0,
                },
            ),
        ]
        .into_iter()
        .chain(
            CutSelectionConfigError::samples()
                .into_iter()
                .map(|(_, source)| {
                    let name = match source {
                        CutSelectionConfigError::ToleranceNotNonNegative { .. } => {
                            "CutSelection::ToleranceNotNonNegative"
                        }
                        CutSelectionConfigError::ToleranceNotPositive { .. } => {
                            "CutSelection::ToleranceNotPositive"
                        }
                        CutSelectionConfigError::LookbackBelowCheckFrequency { .. } => {
                            "CutSelection::LookbackBelowCheckFrequency"
                        }
                        CutSelectionConfigError::ViolationToleranceNotBelowOne { .. } => {
                            "CutSelection::ViolationToleranceNotBelowOne"
                        }
                    };
                    (name, Self::CutSelection(source))
                }),
        )
        .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::ParamsReason;

    #[test]
    fn display_matches_the_pre_migration_text() {
        let expected: [(&str, &str); 8] = [
            (
                "BoundStallingIterationsZero",
                "bound_stalling stopping rule requires iterations >= 1, got 0",
            ),
            (
                "BoundStallingToleranceInvalid",
                "bound_stalling stopping rule requires tolerance to be finite and >= 0, \
                 got -0.5",
            ),
            (
                "GapToleranceMissing",
                "gap stopping rule requires at least one of tolerance / relative_tolerance \
                 to be present",
            ),
            (
                "CostScaleFactorInvalid",
                "modeling.cost_scale_factor (0) must be finite and > 0",
            ),
            (
                "CutSelection::ToleranceNotNonNegative",
                "cut_selection config error: cut_selection.row_activity_tolerance must be \
                 finite and >= 0 (got -1)",
            ),
            (
                "CutSelection::ToleranceNotPositive",
                "cut_selection config error: cut_selection.violation_tolerance must be \
                 finite and > 0 (got 0)",
            ),
            (
                "CutSelection::LookbackBelowCheckFrequency",
                "cut_selection config error: cut_selection.lookback_iterations (2) must be \
                 >= cut_selection.check_frequency (3)",
            ),
            (
                "CutSelection::ViolationToleranceNotBelowOne",
                "cut_selection config error: cut_selection.violation_tolerance must be < 1 \
                 (got 1.5)",
            ),
        ];
        let samples = ParamsReason::samples();
        assert_eq!(expected.len(), samples.len());
        for ((name, reason), (expected_name, text)) in samples.iter().zip(expected) {
            assert_eq!(*name, expected_name);
            assert_eq!(reason.to_string(), text, "{name}");
        }
    }
}
