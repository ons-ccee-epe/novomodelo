//! Single owner of the range each penalty cost must lie in.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PenaltyRange {
    NonNegative,
    Positive,
}

impl PenaltyRange {
    pub(crate) fn of(key: &str) -> Self {
        match key {
            "turbined_cost" | "diversion_cost" | "spillage_cost" | "curtailment_cost" => {
                Self::NonNegative
            }
            _ => Self::Positive,
        }
    }

    pub(crate) fn check(self, value: f64) -> Result<(), String> {
        if !value.is_finite() {
            return Err(format!("penalty value must be finite, got {value}"));
        }
        match self {
            Self::NonNegative if value < 0.0 => {
                Err(format!("penalty value must be >= 0.0, got {value}"))
            }
            Self::Positive if value <= 0.0 => {
                Err(format!("penalty value must be > 0.0, got {value}"))
            }
            _ => Ok(()),
        }
    }
}

/// Names the entity a refused cost belongs to; `kind` is the stem of its id column.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PenaltyOwner {
    kind: &'static str,
    id: i32,
    stage: Option<i32>,
}

impl PenaltyOwner {
    pub(crate) fn entity(kind: &'static str, id: i32) -> Self {
        Self {
            kind,
            id,
            stage: None,
        }
    }

    pub(crate) fn stage_row(kind: &'static str, id: i32, stage: i32) -> Self {
        Self {
            kind,
            id,
            stage: Some(stage),
        }
    }

    pub(crate) fn check(self, key: &str, value: f64) -> Result<(), String> {
        PenaltyRange::of(key)
            .check(value)
            .map_err(|body| match self.stage {
                None => format!("{body} ({} {})", self.kind, self.id),
                Some(stage) => format!("{body} ({} {}, stage {stage})", self.kind, self.id),
            })
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::{PenaltyOwner, PenaltyRange};
    use crate::test_support::PENALTY_RANGE_ORACLE;

    const BOTH: [PenaltyRange; 2] = [PenaltyRange::NonNegative, PenaltyRange::Positive];

    #[test]
    fn check_refuses_non_finite_values_first() {
        for range in BOTH {
            for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                let message = range.check(value).unwrap_err();
                assert!(
                    message.starts_with("penalty value must be finite, got"),
                    "{range:?} {value}: got {message}"
                );
            }
        }
    }

    #[test]
    fn non_negative_accepts_zero_and_refuses_negatives() {
        for value in [-1.0, -f64::MIN_POSITIVE] {
            let message = PenaltyRange::NonNegative.check(value).unwrap_err();
            assert!(message.contains(">= 0.0"), "{value}: got {message}");
        }
        for value in [-0.0, 0.0, f64::from_bits(1), 1.0, f64::MAX] {
            assert_eq!(PenaltyRange::NonNegative.check(value), Ok(()), "{value}");
        }
    }

    #[test]
    fn positive_refuses_zero_and_negatives() {
        for value in [-1.0, -f64::MIN_POSITIVE, -0.0, 0.0] {
            let message = PenaltyRange::Positive.check(value).unwrap_err();
            assert!(message.contains("> 0.0"), "{value}: got {message}");
        }
        for value in [f64::from_bits(1), 1.0, f64::MAX] {
            assert_eq!(PenaltyRange::Positive.check(value), Ok(()), "{value}");
        }
    }

    #[test]
    fn of_matches_the_independent_oracle() {
        for (key, zero_ok) in PENALTY_RANGE_ORACLE {
            let expected = if zero_ok {
                PenaltyRange::NonNegative
            } else {
                PenaltyRange::Positive
            };
            assert_eq!(PenaltyRange::of(key), expected, "{key}");
        }
    }

    #[test]
    fn messages_are_the_shared_bodies() {
        assert_eq!(
            PenaltyRange::Positive.check(0.0),
            Err("penalty value must be > 0.0, got 0".to_string())
        );
        assert_eq!(
            PenaltyRange::NonNegative.check(-1.0),
            Err("penalty value must be >= 0.0, got -1".to_string())
        );
        assert_eq!(
            PenaltyRange::Positive.check(f64::NAN),
            Err("penalty value must be finite, got NaN".to_string())
        );
    }

    #[test]
    fn owner_appends_the_entity() {
        let owner = PenaltyOwner::entity("hydro", 1037);
        assert_eq!(
            owner.check("fpha_violation_cost", 0.0),
            Err("penalty value must be > 0.0, got 0 (hydro 1037)".to_string())
        );
        assert_eq!(owner.check("spillage_cost", 0.0), Ok(()));
    }
}
