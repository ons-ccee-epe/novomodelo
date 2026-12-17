//! Reasons the future-cost-function constructors refuse a loaded checkpoint.

use std::fmt;

use super::CutPoolReason;

/// A future-cost-function load failure; `Display` is the English text.
#[derive(Debug, Clone, PartialEq)]
pub enum FcfReason {
    /// A pool whose stored records a resumed load refuses.
    PoolRecordsRefused {
        /// The pool's id.
        pool: u32,
        /// Why the pool refused its records.
        reason: CutPoolReason,
    },
    /// A checkpoint that holds no pool cuts.
    NoPoolCuts {
        /// The constructor that refused.
        context: &'static str,
    },
    /// Pools whose stored state dimensions differ.
    InconsistentStateDimension {
        /// The constructor that refused.
        context: &'static str,
        /// The stage whose state dimension differs.
        stage: u32,
        /// That stage's state dimension.
        found: u32,
        /// The first stage's state dimension.
        expected: usize,
        /// The first stage, which fixes the expected dimension.
        first_stage: u32,
    },
}

impl fmt::Display for FcfReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PoolRecordsRefused { pool, reason } => write!(f, "pool {pool}: {reason}"),
            Self::NoPoolCuts { context } => write!(f, "{context}: stage_results is empty"),
            Self::InconsistentStateDimension {
                context,
                stage,
                found,
                expected,
                first_stage,
            } => write!(
                f,
                "{context}: inconsistent state_dimension: stage {stage} has {found}, \
                 expected {expected} (from stage {first_stage})"
            ),
        }
    }
}

#[cfg(any(test, feature = "test-support"))]
impl FcfReason {
    /// One reason per variant, named by the variant.
    #[must_use]
    pub fn samples() -> Vec<(&'static str, Self)> {
        vec![
            (
                "NoPoolCuts",
                Self::NoPoolCuts {
                    context: "new_resumed",
                },
            ),
            (
                "InconsistentStateDimension",
                Self::InconsistentStateDimension {
                    context: "new_resumed",
                    stage: 4,
                    found: 7,
                    expected: 5,
                    first_stage: 0,
                },
            ),
        ]
        .into_iter()
        .chain(CutPoolReason::samples().into_iter().map(|(_, reason)| {
            let name = match reason {
                CutPoolReason::ResumedPrefixSlotEmpty { .. } => {
                    "PoolRecordsRefused::ResumedPrefixSlotEmpty"
                }
            };
            (name, Self::PoolRecordsRefused { pool: 2, reason })
        }))
        .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::FcfReason;

    #[test]
    fn display_matches_the_pre_migration_text() {
        let expected: [(&str, &str); 3] = [
            ("NoPoolCuts", "new_resumed: stage_results is empty"),
            (
                "InconsistentStateDimension",
                "new_resumed: inconsistent state_dimension: stage 4 has 7, expected 5 (from \
                 stage 0)",
            ),
            (
                "PoolRecordsRefused::ResumedPrefixSlotEmpty",
                "pool 2: slot 1 is inside the protected prefix of 3 but holds no record",
            ),
        ];
        let samples = FcfReason::samples();
        assert_eq!(expected.len(), samples.len());
        for ((name, reason), (expected_name, text)) in samples.iter().zip(expected) {
            assert_eq!(*name, expected_name);
            assert_eq!(reason.to_string(), text, "{name}");
        }
    }
}
