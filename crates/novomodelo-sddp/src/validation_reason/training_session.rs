//! Reasons a training session refuses to start.

use std::fmt;

use crate::setup::node_graph::NodeId;

/// A training-session failure; `Display` is the English text.
#[derive(Debug, Clone, PartialEq)]
pub enum TrainingSessionReason {
    /// Enumerated training on two or more ranks over a graph with interior branching.
    EnumeratedInteriorBranchingAcrossRanks {
        /// A non-leaf node that is not shared by every root-to-leaf path.
        node_id: NodeId,
    },
}

impl fmt::Display for TrainingSessionReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EnumeratedInteriorBranchingAcrossRanks { node_id } => write!(
                f,
                "enumerated training at world >= 2 requires a graph with no interior \
                 branching (a deterministic trunk + terminal fan): node {node_id} is a \
                 non-leaf node not shared by every root→leaf path — the enumerated \
                 forward's per-rank state exchange is elided for it, so the replicated \
                 backward would cut against a zeroed incoming state on any rank that never \
                 visits it, pending the interior-node state-exchange fix"
            ),
        }
    }
}

#[cfg(any(test, feature = "test-support"))]
impl TrainingSessionReason {
    /// One reason per variant, named by the variant.
    #[must_use]
    pub fn samples() -> Vec<(&'static str, Self)> {
        vec![(
            "EnumeratedInteriorBranchingAcrossRanks",
            Self::EnumeratedInteriorBranchingAcrossRanks { node_id: NodeId(1) },
        )]
    }
}

#[cfg(test)]
mod tests {
    use super::TrainingSessionReason;

    #[test]
    fn display_matches_the_pre_migration_text() {
        let expected: [(&str, &str); 1] = [(
            "EnumeratedInteriorBranchingAcrossRanks",
            "enumerated training at world >= 2 requires a graph with no interior branching (a \
             deterministic trunk + terminal fan): node 1 is a non-leaf node not shared by every \
             root→leaf path — the enumerated forward's per-rank state exchange is elided for \
             it, so the replicated backward would cut against a zeroed incoming state on any \
             rank that never visits it, pending the interior-node state-exchange fix",
        )];
        let samples = TrainingSessionReason::samples();
        assert_eq!(expected.len(), samples.len());
        for ((name, reason), (expected_name, text)) in samples.iter().zip(expected) {
            assert_eq!(*name, expected_name);
            assert_eq!(reason.to_string(), text, "{name}");
        }
    }
}
