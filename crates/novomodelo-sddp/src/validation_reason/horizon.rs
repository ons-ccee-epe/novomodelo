//! Reasons a horizon mode refuses its stage count.

use std::fmt;

/// A horizon-mode failure; `Display` is the English text.
#[derive(Debug, Clone, PartialEq)]
pub enum HorizonReason {
    /// A finite horizon with fewer than two stages.
    TooFewStages {
        /// The stage count the horizon was built with.
        num_stages: usize,
    },
}

impl fmt::Display for HorizonReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooFewStages { num_stages } => write!(
                f,
                "HorizonMode::Finite requires at least 2 stages, got {num_stages}"
            ),
        }
    }
}

#[cfg(any(test, feature = "test-support"))]
impl HorizonReason {
    /// One reason per variant, named by the variant.
    #[must_use]
    pub fn samples() -> Vec<(&'static str, Self)> {
        vec![("TooFewStages", Self::TooFewStages { num_stages: 1 })]
    }
}

#[cfg(test)]
mod tests {
    use super::HorizonReason;

    #[test]
    fn display_matches_the_pre_migration_text() {
        let expected: [(&str, &str); 1] = [(
            "TooFewStages",
            "HorizonMode::Finite requires at least 2 stages, got 1",
        )];
        let samples = HorizonReason::samples();
        assert_eq!(expected.len(), samples.len());
        for ((name, reason), (expected_name, text)) in samples.iter().zip(expected) {
            assert_eq!(*name, expected_name);
            assert_eq!(reason.to_string(), text, "{name}");
        }
    }
}
