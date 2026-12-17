//! Single owner of the range each penalty cost must lie in.

use novomodelo_core::{EntityId, EntityLabel, entity_label::EntityKind};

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

#[derive(Clone, Copy)]
pub(crate) enum OwnerKind {
    Line,
    Ncs,
}

impl OwnerKind {
    fn word(self) -> &'static str {
        match self {
            Self::Line => "line",
            Self::Ncs => "ncs",
        }
    }
}

/// Names the line or non-controllable source a refused cost belongs to; every
/// entity with an [`EntityKind`] is cited by [`EntityLabel`] instead.
#[derive(Clone, Copy)]
pub(crate) struct PenaltyOwner {
    kind: OwnerKind,
    id: EntityId,
    stage: Option<i32>,
}

impl PenaltyOwner {
    pub(crate) fn entity(kind: OwnerKind, id: EntityId) -> Self {
        Self {
            kind,
            id,
            stage: None,
        }
    }

    pub(crate) fn stage_row(kind: OwnerKind, id: EntityId, stage: i32) -> Self {
        Self {
            kind,
            id,
            stage: Some(stage),
        }
    }

    pub(crate) fn check(self, key: &str, value: f64) -> Result<(), String> {
        let kind = self.kind.word();
        let id = self.id;
        PenaltyRange::of(key)
            .check(value)
            .map_err(|body| match self.stage {
                None => format!("{body} ({kind} {id})"),
                Some(stage) => format!("{body} ({kind} {id}, stage {stage})"),
            })
    }
}

pub(crate) fn check_stage_row(
    kind: EntityKind,
    id: EntityId,
    stage: i32,
    key: &str,
    value: f64,
) -> Result<(), String> {
    let label = EntityLabel::new(kind, None, id);
    PenaltyRange::of(key)
        .check(value)
        .map_err(|body| format!("{label}, stage {stage}: {body}"))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::{OwnerKind, PenaltyOwner, PenaltyRange};
    use crate::test_support::PENALTY_RANGE_ORACLE;
    use novomodelo_core::EntityId;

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
        let line = PenaltyOwner::entity(OwnerKind::Line, EntityId(7));
        assert_eq!(
            line.check("exchange_cost", 0.0),
            Err("penalty value must be > 0.0, got 0 (line 7)".to_string())
        );
        let ncs_row = PenaltyOwner::stage_row(OwnerKind::Ncs, EntityId(3), 4);
        assert_eq!(
            ncs_row.check("curtailment_cost", -1.0),
            Err("penalty value must be >= 0.0, got -1 (ncs 3, stage 4)".to_string())
        );
        assert_eq!(ncs_row.check("curtailment_cost", 0.0), Ok(()));
    }
}
