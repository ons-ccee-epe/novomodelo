//! Reasons a `system/` entity file fails the schema check.

use std::fmt;

/// A schema failure of a `system/` entity file; `Display` is the English text.
#[derive(Debug, Clone, PartialEq)]
pub enum SystemReason {
    /// A thermal plant whose `anticipated_config.lead_stages` is zero.
    LeadStagesZero,
}

impl fmt::Display for SystemReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LeadStagesZero => f.write_str("lead_stages must be >= 1, got 0"),
        }
    }
}

#[cfg(any(test, feature = "test-support"))]
impl SystemReason {
    /// One reason per variant, named by the variant.
    #[must_use]
    pub fn samples() -> Vec<(&'static str, Self)> {
        vec![("LeadStagesZero", Self::LeadStagesZero)]
    }
}

#[cfg(test)]
mod tests {
    use super::SystemReason;
    use super::SystemReason::LeadStagesZero;

    #[test]
    fn thermal_pumping_ncs_display_matches_the_pre_migration_text() {
        let table: [(SystemReason, &str); 1] =
            [(LeadStagesZero, "lead_stages must be >= 1, got 0")];
        assert_eq!(table.len(), SystemReason::samples().len());
        for (reason, expected) in table {
            assert_eq!(reason.to_string(), expected);
        }
    }
}
