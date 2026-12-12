//! Reasons the training loop's basis exchange refuses a payload.

use std::fmt;

/// Which basis payload a count refusal concerns.
#[derive(Debug, Clone, PartialEq)]
pub enum BasisPayload {
    /// The payload rank 0 broadcasts.
    RootBroadcast,
    /// The payload one rank contributes to a gather.
    Gathered {
        /// The rank whose payload overflows.
        rank: usize,
        /// The node the payload belongs to.
        node: usize,
    },
}

/// A training-loop failure; `Display` is the English text.
#[derive(Debug, Clone, PartialEq)]
pub enum TrainingReason {
    /// A basis payload whose length does not fit an MPI `i32` count.
    BasisPayloadExceedsMpiCount {
        /// The collective operation that carries the payload.
        operation: &'static str,
        /// The payload that overflows.
        payload: BasisPayload,
    },
}

impl fmt::Display for TrainingReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BasisPayloadExceedsMpiCount { operation, payload } => match payload {
                BasisPayload::RootBroadcast => {
                    write!(f, "{operation}: rank 0's payload does not fit an i32 count")
                }
                BasisPayload::Gathered { rank, node } => write!(
                    f,
                    "{operation}: rank {rank}'s basis payload at node {node} does not fit an i32 \
                     count"
                ),
            },
        }
    }
}

#[cfg(any(test, feature = "test-support"))]
impl TrainingReason {
    /// One reason per variant, named by the variant.
    #[must_use]
    pub fn samples() -> Vec<(&'static str, Self)> {
        vec![
            (
                "BasisPayloadExceedsMpiCount::RootBroadcast",
                Self::BasisPayloadExceedsMpiCount {
                    operation: "broadcast_basis_cache",
                    payload: BasisPayload::RootBroadcast,
                },
            ),
            (
                "BasisPayloadExceedsMpiCount::Gathered",
                Self::BasisPayloadExceedsMpiCount {
                    operation: "gather_basis_store",
                    payload: BasisPayload::Gathered { rank: 1, node: 4 },
                },
            ),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::TrainingReason;

    #[test]
    fn display_matches_the_pre_migration_text() {
        let expected: [(&str, &str); 2] = [
            (
                "BasisPayloadExceedsMpiCount::RootBroadcast",
                "broadcast_basis_cache: rank 0's payload does not fit an i32 count",
            ),
            (
                "BasisPayloadExceedsMpiCount::Gathered",
                "gather_basis_store: rank 1's basis payload at node 4 does not fit an i32 count",
            ),
        ];
        let samples = TrainingReason::samples();
        assert_eq!(expected.len(), samples.len());
        for ((name, reason), (expected_name, text)) in samples.iter().zip(expected) {
            assert_eq!(*name, expected_name);
            assert_eq!(reason.to_string(), text, "{name}");
        }
    }
}
