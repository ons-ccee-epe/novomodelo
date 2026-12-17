//! Reasons the backward-pass LP setup refuses an external node.

use std::fmt;

use novomodelo_stochastic::EntityClass;

use crate::setup::node_graph::NodeId;

/// A backward-pass LP-setup failure; `Display` is the English text.
#[derive(Debug, Clone, PartialEq)]
pub enum BackwardLpSetupReason {
    /// An external node realizes a scenario column for a class that has no external library.
    ExternalNodeClassWithoutLibrary {
        /// The enumerated external node's id.
        node_id: NodeId,
        /// The stage whose noise is assembled.
        stage: usize,
        /// The scenario column the node realizes.
        column: usize,
        /// The noise class.
        class: EntityClass,
    },
}

impl fmt::Display for BackwardLpSetupReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ExternalNodeClassWithoutLibrary {
                node_id,
                stage,
                column,
                class,
            } => write!(
                f,
                "enumerated external node {node_id} at stage {stage} realizes scenario column \
                 {column} for the {class} class, but no external {class} scenario library is \
                 present",
                class = class.as_str()
            ),
        }
    }
}

#[cfg(any(test, feature = "test-support"))]
impl BackwardLpSetupReason {
    /// One reason per variant, named by the variant.
    #[must_use]
    pub fn samples() -> Vec<(&'static str, Self)> {
        vec![(
            "ExternalNodeClassWithoutLibrary",
            Self::ExternalNodeClassWithoutLibrary {
                node_id: NodeId(7),
                stage: 1,
                column: 2,
                class: EntityClass::Inflow,
            },
        )]
    }
}

#[cfg(test)]
mod tests {
    use super::BackwardLpSetupReason;

    #[test]
    fn display_matches_the_pre_migration_text() {
        let expected: [(&str, &str); 1] = [(
            "ExternalNodeClassWithoutLibrary",
            "enumerated external node 7 at stage 1 realizes scenario column 2 for the inflow \
             class, but no external inflow scenario library is present",
        )];
        let samples = BackwardLpSetupReason::samples();
        assert_eq!(expected.len(), samples.len());
        for ((name, reason), (expected_name, text)) in samples.iter().zip(expected) {
            assert_eq!(*name, expected_name);
            assert_eq!(reason.to_string(), text, "{name}");
        }
    }
}
