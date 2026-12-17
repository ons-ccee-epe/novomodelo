//! Reasons a resumed cut pool refuses its stored records.

use std::fmt;

/// A resumed-pool failure; `Display` is the English text.
#[derive(Debug, Clone, PartialEq)]
pub enum CutPoolReason {
    /// A slot inside the protected prefix that no stored record fills.
    ResumedPrefixSlotEmpty {
        /// The empty slot.
        slot: usize,
        /// The length of the protected prefix.
        prefix: usize,
    },
}

impl fmt::Display for CutPoolReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ResumedPrefixSlotEmpty { slot, prefix } => write!(
                f,
                "slot {slot} is inside the protected prefix of {prefix} but holds no record"
            ),
        }
    }
}

#[cfg(any(test, feature = "test-support"))]
impl CutPoolReason {
    /// One reason per variant, named by the variant.
    #[must_use]
    pub fn samples() -> Vec<(&'static str, Self)> {
        vec![(
            "ResumedPrefixSlotEmpty",
            Self::ResumedPrefixSlotEmpty { slot: 1, prefix: 3 },
        )]
    }
}

#[cfg(test)]
mod tests {
    use super::CutPoolReason;

    #[test]
    fn display_matches_the_pre_migration_text() {
        let expected: [(&str, &str); 1] = [(
            "ResumedPrefixSlotEmpty",
            "slot 1 is inside the protected prefix of 3 but holds no record",
        )];
        let samples = CutPoolReason::samples();
        assert_eq!(expected.len(), samples.len());
        for ((name, reason), (expected_name, text)) in samples.iter().zip(expected) {
            assert_eq!(*name, expected_name);
            assert_eq!(reason.to_string(), text, "{name}");
        }
    }
}
