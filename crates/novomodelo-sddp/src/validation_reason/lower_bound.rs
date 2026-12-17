//! Reasons the lower-bound evaluation refuses a policy graph.

use std::fmt;

/// A lower-bound failure; `Display` is the English text.
#[derive(Debug, Clone, PartialEq)]
pub enum LowerBoundReason {
    /// A policy graph whose stage 0 holds several nodes.
    SeveralRootNodes,
}

impl fmt::Display for LowerBoundReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SeveralRootNodes => f.write_str(
                "lower bound: stage 0 holds more than one node; evaluating the root requires a \
                 reserved root source for P(root→n) across siblings, not yet built",
            ),
        }
    }
}

#[cfg(any(test, feature = "test-support"))]
impl LowerBoundReason {
    /// One reason per variant, named by the variant.
    #[must_use]
    pub fn samples() -> Vec<(&'static str, Self)> {
        vec![("SeveralRootNodes", Self::SeveralRootNodes)]
    }
}

#[cfg(test)]
mod tests {
    use super::LowerBoundReason;

    #[test]
    fn display_matches_the_pre_migration_text() {
        let expected: [(&str, &str); 1] = [(
            "SeveralRootNodes",
            "lower bound: stage 0 holds more than one node; evaluating the root requires a \
             reserved root source for P(root→n) across siblings, not yet built",
        )];
        let samples = LowerBoundReason::samples();
        assert_eq!(expected.len(), samples.len());
        for ((name, reason), (expected_name, text)) in samples.iter().zip(expected) {
            assert_eq!(*name, expected_name);
            assert_eq!(reason.to_string(), text, "{name}");
        }
    }
}
