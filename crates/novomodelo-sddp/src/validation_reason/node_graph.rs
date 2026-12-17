//! Reasons the policy-graph shape refuses an enumeration.

use std::fmt;

/// A policy-graph shape failure; `Display` is the English text.
#[derive(Debug, Clone, PartialEq)]
pub enum NodeGraphReason {
    /// An enumerated scenario count whose root-to-leaf path-product-sum overflows `u64`.
    EnumeratedScenarioCountOverflow,
}

impl fmt::Display for NodeGraphReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EnumeratedScenarioCountOverflow => f.write_str(
                "enumerated scenario count exceeds u64: the policy graph's root→leaf \
                 path-product-sum (Π |Ω| per path, summed over paths) overflows",
            ),
        }
    }
}

#[cfg(any(test, feature = "test-support"))]
impl NodeGraphReason {
    /// One reason per variant, named by the variant.
    #[must_use]
    pub fn samples() -> Vec<(&'static str, Self)> {
        vec![(
            "EnumeratedScenarioCountOverflow",
            Self::EnumeratedScenarioCountOverflow,
        )]
    }
}

#[cfg(test)]
mod tests {
    use super::NodeGraphReason;

    #[test]
    fn display_matches_the_pre_migration_text() {
        let expected: [(&str, &str); 1] = [(
            "EnumeratedScenarioCountOverflow",
            "enumerated scenario count exceeds u64: the policy graph's root→leaf \
             path-product-sum (Π |Ω| per path, summed over paths) overflows",
        )];
        let samples = NodeGraphReason::samples();
        assert_eq!(expected.len(), samples.len());
        for ((name, reason), (expected_name, text)) in samples.iter().zip(expected) {
            assert_eq!(*name, expected_name);
            assert_eq!(reason.to_string(), text, "{name}");
        }
    }
}
